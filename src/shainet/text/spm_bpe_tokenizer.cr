require "json"

module SHAInet
  # SentencePiece-style BPE from a HuggingFace tokenizer.json, as Gemma ships it: spaces normalized to
  # U+2581, BPE over characters (no GPT-2 byte map), byte fallback (<0xNN>) for characters outside the
  # vocabulary, and added tokens matched literally before anything else. Used by Breeze TTS 2's
  # T5Gemma2 text encoder.
  #
  # The tokenizer.json's pre-tokenizer splits on " ", which its normalizer has already replaced, so
  # each span between added tokens is merged as one piece, as HF does.
  class SPMBPETokenizer
    getter vocab = Hash(String, Int32).new
    getter inv_vocab = [] of String
    getter bos_id : Int32?
    @merges : Hash(Int64, Tuple(Int32, Int32)) # (a << 32 | b) -> {rank, merged id}
    @byte_ids = Array(Int32).new(256, -1)
    @added = Hash(String, Int32).new
    # Added tokens by first character, longest first. A regex union of Gemma's 6428 added tokens is
    # beyond PCRE's pattern size limit.
    @added_by_char = Hash(Char, Array(String)).new
    @add_bos : Bool

    # `config_path` is tokenizer_config.json, read for add_bos_token and bos_token only. It is matched
    # rather than parsed: Gemma's carries model_max_length = 1e30, which no JSON integer type holds.
    def self.from_hf(path : String, config_path : String? = nil) : SPMBPETokenizer
      add_bos = false
      bos = nil.as(String?)
      if config_path && File.exists?(config_path)
        cfg = File.read(config_path)
        add_bos = cfg.match(/"add_bos_token"\s*:\s*true/) != nil
        bos = cfg.match(/"bos_token"\s*:\s*"([^"]+)"/).try(&.[1])
      end
      new(JSON.parse(File.read(path)), add_bos, bos)
    end

    def initialize(data : JSON::Any, add_bos : Bool = false, bos_token : String? = nil)
      model = data["model"]
      raise ArgumentError.new("expected a BPE tokenizer.json, got #{model["type"]?}") unless model["type"]?.try(&.as_s?) == "BPE"
      model["vocab"].as_h.each { |tok, id| @vocab[tok] = id.as_i }
      data["added_tokens"]?.try &.as_a.each do |t|
        tok = t["content"].as_s
        id = t["id"].as_i
        @vocab[tok] = id
        @added[tok] = id
      end
      max_id = @vocab.values.max? || 0
      @inv_vocab = Array(String).new(max_id + 1, "")
      @vocab.each { |tok, id| @inv_vocab[id] = tok }
      @merges = Hash(Int64, Tuple(Int32, Int32)).new(initial_capacity: model["merges"].as_a.size)
      model["merges"].as_a.each_with_index do |m, rank|
        a, b = if arr = m.as_a?
                 {arr[0].as_s, arr[1].as_s}
               else
                 parts = m.as_s.split(' ', 2)
                 {parts[0], parts[1]? || ""}
               end
        ia, ib, im = @vocab[a]?, @vocab[b]?, @vocab[a + b]?
        next unless ia && ib && im
        key = (ia.to_i64 << 32) | ib.to_i64
        @merges[key] = {rank, im} unless @merges.has_key?(key)
      end
      256.times { |b| @byte_ids[b] = @vocab["<0x#{b.to_s(16, upcase: true).rjust(2, '0')}>"]? || -1 }
      @added.each_key { |t| (@added_by_char[t[0]] ||= [] of String) << t unless t.empty? }
      @added_by_char.each_value(&.sort_by! { |t| -t.bytesize })
      @add_bos = add_bos
      @bos_id = bos_token.try { |t| @vocab[t]? } || @vocab["<bos>"]?
    end

    def token_id(token : String) : Int32
      @vocab[token]? || raise ArgumentError.new("token #{token.inspect} is not in the vocabulary")
    end

    # Token ids for `text`. With `add_special_tokens` a BOS is prepended when the tokenizer config
    # asks for one (Gemma: add_bos_token true), as HF's tokenizer(text) does.
    def encode(text : String, add_special_tokens : Bool = false) : Array(Int32)
      text = text.scrub unless text.valid_encoding?
      ids = [] of Int32
      if add_special_tokens && @add_bos && (b = @bos_id)
        ids << b
      end
      start = 0 # byte offset of the pending plain span
      reader = Char::Reader.new(text)
      while reader.has_next?
        pos = reader.pos
        if (cands = @added_by_char[reader.current_char]?) && (hit = cands.find { |t| text.byte_slice?(pos, t.bytesize) == t })
          encode_piece(text.byte_slice(start, pos - start), ids) if pos > start
          ids << @added[hit]
          start = pos + hit.bytesize
          reader.pos = start
          next
        end
        reader.next_char
      end
      encode_piece(text.byte_slice(start, text.bytesize - start), ids) if start < text.bytesize
      ids
    end

    def decode(ids : Array(Int32)) : String
      bytes = IO::Memory.new
      ids.each do |id|
        tok = @inv_vocab[id]? || ""
        if tok.size == 6 && tok.starts_with?("<0x") && tok.ends_with?('>')
          bytes.write_byte(tok[3, 2].to_u8(16))
        else
          bytes << tok.gsub('\u2581', ' ')
        end
      end
      String.new(bytes.to_slice)
    end

    # BPE over the characters of one span, lowest-rank merge first and leftmost on ties. Characters
    # missing from the vocabulary become byte tokens and never merge.
    private def encode_piece(text : String, ids : Array(Int32))
      norm = text.gsub(' ', '\u2581')
      syms = [] of Int32
      norm.each_char do |ch|
        if id = @vocab[ch.to_s]?
          syms << id
        else
          ch.to_s.each_byte { |b| syms << -1 - b.to_i } # byte-fallback marker
        end
      end
      n = syms.size
      return if n == 0
      nxt = Array(Int32).new(n) { |i| i + 1 < n ? i + 1 : -1 }
      prv = Array(Int32).new(n) { |i| i - 1 }
      alive = Array(Bool).new(n, true)
      heap = [] of Int64
      push = ->(i : Int32) do
        j = nxt[i]
        if j >= 0 && syms[i] >= 0 && syms[j] >= 0
          if m = @merges[(syms[i].to_i64 << 32) | syms[j].to_i64]?
            heap_push(heap, (m[0].to_i64 << 32) | i.to_i64)
          end
        end
        nil
      end
      (0...n - 1).each { |i| push.call(i) }
      until heap.empty?
        key = heap_pop(heap)
        rank = (key >> 32).to_i32
        i = (key & 0xFFFFFFFF).to_i32
        next unless alive[i]
        j = nxt[i]
        next if j < 0 || syms[i] < 0 || syms[j] < 0
        m = @merges[(syms[i].to_i64 << 32) | syms[j].to_i64]?
        next unless m && m[0] == rank
        syms[i] = m[1]
        alive[j] = false
        k = nxt[j]
        nxt[i] = k
        prv[k] = i if k >= 0
        push.call(prv[i]) if prv[i] >= 0
        push.call(i)
      end
      i = 0
      while i >= 0
        s = syms[i]
        ids << (s >= 0 ? s : @byte_ids[-1 - s])
        i = nxt[i]
      end
    end

    private def heap_push(h : Array(Int64), v : Int64)
      h << v
      i = h.size - 1
      while i > 0
        p = (i - 1) >> 1
        break if h[p] <= v
        h[i] = h[p]
        i = p
      end
      h[i] = v
    end

    private def heap_pop(h : Array(Int64)) : Int64
      top = h[0]
      last = h.pop
      return top if h.empty?
      i = 0
      n = h.size
      loop do
        l = 2 * i + 1
        break if l >= n
        c = (l + 1 < n && h[l + 1] < h[l]) ? l + 1 : l
        break if h[c] >= last
        h[i] = h[c]
        i = c
      end
      h[i] = last
      top
    end
  end
end
