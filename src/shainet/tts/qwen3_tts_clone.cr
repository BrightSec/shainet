require "json"
require "./qwen3_tts_speaker_encoder"
require "./qwen3_tts_speech_encoder"

module SHAInet
  class Qwen3TTS
    # A cloned voice for a Base model: the reference clip's speaker embedding, and for in-context
    # (ICL) cloning its codes and transcript too. Save it once (to_json) and reuse it for every line a
    # character speaks: the identity then stays fixed instead of being re-derived per request.
    #
    # x-vector only (no transcript): the talker is conditioned on the embedding alone. ICL: the talker
    # also sees the reference text and audio codes as a prefix it continues from, which carries accent,
    # pacing and recording character much more closely.
    class Voice
      include JSON::Serializable

      getter speaker_embedding : Array(Float32)
      getter ref_text : String?
      getter ref_codes : Array(Array(Int32))?

      def initialize(@speaker_embedding : Array(Float32), @ref_text : String? = nil,
                     @ref_codes : Array(Array(Int32))? = nil)
      end

      def icl? : Bool
        codes = @ref_codes
        !!(@ref_text.presence && codes && !codes.empty?)
      end
    end

    LEFT_CONTEXT = 25

    @speaker_encoder : Qwen3TTSSpeakerEncoder? = nil
    @speech_encoder : Qwen3TTSSpeechEncoder? = nil

    def base? : Bool
      @model_type == "base"
    end

    # The Base model's speaker encoder (tensors under speaker_encoder. in model.safetensors).
    def speaker_encoder : Qwen3TTSSpeakerEncoder
      @speaker_encoder ||= begin
        raise ArgumentError.new("#{@model_type} model has no speaker encoder; voice cloning needs a Base model") unless base?
        cfg = JSON.parse(File.read(File.join(@dir, "config.json")))["speaker_encoder_config"]?
        Qwen3TTSSpeakerEncoder.new(@sf, cfg)
      end
    end

    # The speech-tokenizer encoder from <dir>/speech_tokenizer, loaded on first use.
    def speech_encoder : Qwen3TTSSpeechEncoder
      @speech_encoder ||= Qwen3TTSSpeechEncoder.new(File.join(@dir, "speech_tokenizer"))
    end

    # Build a voice from a reference clip (24 kHz mono samples). With `ref_text`, the clip's
    # transcript, the voice is ICL; without it, x-vector only.
    def clone_voice(samples : Array(Float32), ref_text : String? = nil) : Voice
      emb = speaker_encoder.embed(samples)
      if t = ref_text.presence
        Voice.new(emb, t, speech_encoder.encode(samples))
      else
        Voice.new(emb)
      end
    end

    # Prompt and trailing text rows for speaking `text_ids` in `voice`, following the reference's
    # generate() for voice_clone_prompt. Streaming text (the reference's default for cloning): text
    # enters one token per generated frame through `trailing`.
    #
    #   role      text(<|im_start|>assistant\n)
    #   codec tag tts_pad x (n-2), tts_bos  +  codec[think.., lang.., think_eos, SPEAKER EMBEDDING, pad]
    #   ICL       text(ref ++ text), tts_eos   summed row-wise with   codec[bos], ref frames (16 codes summed)
    #             over the shorter of the two; the rest of the text becomes `trailing`
    #   x-vector  text(first token) + codec[bos]; trailing = text(rest), tts_eos
    def clone_prompt(text_ids : Array(Int32), voice : Voice, language : String,
                     streaming : Bool = true) : {SimpleMatrix, SimpleMatrix?}
      raise ArgumentError.new("voice cloning needs a Base model, this is #{@model_type}") unless base?
      d = @hidden
      emb = voice.speaker_embedding
      raise ArgumentError.new("speaker embedding is #{emb.size} wide, the talker is #{d}") unless emb.size == d
      lang = language.downcase
      lang_id = lang == "auto" ? nil : (@languages[lang]? || raise ArgumentError.new("unsupported language #{language}; supported: auto, #{@languages.keys.join(", ")}"))
      tag = lang_id ? [@think, @think_bos, lang_id, @think_eos] : [@nothink, @think_bos, @think_eos]
      codec = Qwen3TTS.vcat([codec_rows(tag), row(emb), codec_rows([@codec_pad])])
      bos_eos_pad = text_embed([@tts_bos, @tts_eos, @tts_pad])
      n = codec.rows # tag + speaker + pad: the head rows (bos goes elsewhere)
      head = SimpleMatrix.new(n, d)
      n.times do |r|
        src = r == n - 1 ? 0 : 2
        d.times { |c| head.data[r * d + c] = bos_eos_pad.data[src * d + c] + codec.data[r * d + c] }
      end
      parts = [text_embed(ROLE_IDS), head]
      bos = codec_rows([@codec_bos])
      eos_row = row(bos_eos_pad.data[d, d])
      pad_row = row(bos_eos_pad.data[2 * d, d])
      trailing = nil.as(SimpleMatrix?)

      if voice.icl?
        ref_ids = @tokenizer.encode(voice.ref_text.not_nil!)
        txt = Qwen3TTS.vcat([text_embed(ref_ids + text_ids), eos_row])
        codes = Qwen3TTS.vcat([bos, frame_rows(voice.ref_codes.not_nil!)])
        if streaming
          if txt.rows > codes.rows
            parts << add_rows(slice(txt, 0, codes.rows), codes)
            trailing = slice(txt, codes.rows, txt.rows - codes.rows)
          else
            padded = Qwen3TTS.vcat([txt] + Array.new(codes.rows - txt.rows) { pad_row })
            parts << add_rows(padded, codes)
            trailing = pad_row
          end
        else
          pad_codec = codec_rows(Array.new(txt.rows) { @codec_pad })
          parts << add_rows(txt, pad_codec)
          parts << add_rows(codes, Qwen3TTS.vcat(Array.new(codes.rows) { pad_row }))
          trailing = pad_row
        end
      elsif streaming
        txt = text_embed(text_ids)
        parts << add_rows(slice(txt, 0, 1), bos)
        trailing = Qwen3TTS.vcat([slice(txt, 1, txt.rows - 1), eos_row].reject { |m| m.rows == 0 })
      else
        txt = Qwen3TTS.vcat([text_embed(text_ids), eos_row])
        parts << add_rows(txt, codec_rows(Array.new(txt.rows) { @codec_pad }))
        parts << add_rows(pad_row, bos)
      end
      {Qwen3TTS.vcat(parts), trailing}
    end

    # Code frames for `text` in a cloned voice.
    def generate_clone(text : String, voice : Voice, language : String = "auto",
                       sampling : Sampling = Sampling.new, max_frames : Int32 = 4096,
                       &on_frame : Array(Int32) ->) : Array(Array(Int32))
      prompt, trailing = clone_prompt(@tokenizer.encode(text), voice, language)
      generate_from(prompt, trailing, sampling, max_frames, &on_frame)
    end

    # Text to mono float samples in a cloned voice. For an ICL voice the vocoder runs over the
    # reference codes followed by the new ones (the continuation needs that left context), and the
    # reference's share of the samples is cut off again, as the reference implementation does.
    def synthesize_clone(text : String, voice : Voice, language : String = "auto",
                         sampling : Sampling = Sampling.new, max_frames : Int32 = 4096) : Array(Float32)
      frames = generate_clone(text, voice, language, sampling, max_frames) { }
      return [] of Float32 if frames.empty?
      # Only the last LEFT_CONTEXT reference frames go through the vocoder: that is the context the
      # reference's own chunked_decode gives every chunk after the first, and the vocoder (causal convs,
      # 72-frame attention window) needs no more. Decoding the whole clip each time doubled the
      # vocoder's work for a 6 s reference.
      ref = voice.icl? ? voice.ref_codes.not_nil!.last(LEFT_CONTEXT) : [] of Array(Int32)
      wav = vocoder.decode(ref + frames)
      ref.empty? ? wav : wav[(ref.size * vocoder.samples_per_frame)..]
    end

    # The 16 code embeddings of each frame summed: [frames, hidden].
    private def frame_rows(frames : Array(Array(Int32))) : SimpleMatrix
      d = @hidden
      m = SimpleMatrix.new(frames.size, d)
      frames.each_with_index do |f, r|
        e0 = @codec_emb.data
        d.times { |c| m.data[r * d + c] = e0[f[0] * d + c] }
        (1...@num_groups).each do |g|
          e = @cp_emb[g - 1].data
          d.times { |c| m.data[r * d + c] += e[f[g] * d + c] }
        end
      end
      m
    end

    private def row(v : Array(Float32)) : SimpleMatrix
      m = SimpleMatrix.new(1, v.size)
      v.each_with_index { |x, i| m.data[i] = x }
      m
    end

    private def slice(m : SimpleMatrix, r0 : Int32, n : Int32) : SimpleMatrix
      s = SimpleMatrix.new(n, m.cols)
      (s.data.to_unsafe).copy_from(m.data.to_unsafe + r0.to_i64 * m.cols, n * m.cols) if n > 0
      s
    end

    private def add_rows(a : SimpleMatrix, b : SimpleMatrix) : SimpleMatrix
      raise ArgumentError.new("add_rows #{a.rows}x#{a.cols} + #{b.rows}x#{b.cols}") unless a.rows == b.rows && a.cols == b.cols
      m = SimpleMatrix.new(a.rows, a.cols)
      m.data.size.times { |i| m.data[i] = a.data[i] + b.data[i] }
      m
    end
  end
end
