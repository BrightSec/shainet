require "./spec_helper"
require "../examples/openai_server"
require "../examples/agent"

private class ScriptTokenizer < SHAInet::BPETokenizer
  def initialize(@pieces : Array(String))
    super()
    vocab["<|im_start|>"] = 20
    vocab["<|im_end|>"] = 21
  end

  def encode(text : String) : Array(Int32)
    Array.new(text.bytesize, 0)
  end

  def decode(ids : Array(Int32)) : String
    ids.map { |id| @pieces[id]? || "" }.join
  end
end

private class ScriptNetwork < SHAInet::Network
  def initialize(@script : Array(Int32))
    super()
    @step = 0
  end

  def clear_cache!
    @step = 0
  end

  def drop_saved_cache!
  end

  def save_cache!(positions : Int32)
  end

  def run(input : Array(Int32), *, return_matrix : Bool, stealth : Bool = false) : SHAInet::SimpleMatrix
    id = @script[{@step, @script.size - 1}.min]
    @step += 1
    SHAInet::SimpleMatrix.from_a([Array.new(32) { |j| j == id ? 100.0 : -100.0 }])
  end
end

private def recurrent_engine(huginn : Bool, script : Array(Int32), *, thinking = false)
  net = ScriptNetwork.new(script)
  norm = SHAInet::RMSNorm.new(2)
  layer = SHAInet::RecurrentStack::Layer.new(SHAInet::LlamaBlock.new(2, 1, 2), norm, norm, 2)
  adapter = SHAInet::SimpleMatrix.new(4, 2) if huginn
  net.add_recurrent_stack(SHAInet::RecurrentStack.new([layer], norm, 2, 1024, adapter: adapter))
  tok = SHAInet::BPETokenizer.new
  tok.hf_mode = true
  tokens = huginn ? %w[<|begin_text|> <|begin_header|> <|end_header|> <|end_turn|> <|end_text|>] : %w[<|endoftext|> <|im_start|> <|im_end|> <think> </think>]
  tokens << "A"
  tokens.each_with_index do |text, id|
    tok.vocab[text] = id
    tok.inv_vocab << text
  end
  256.times do |i|
    text = SHAInet::BPETokenizer.byte_to_unicode(i.to_u8).to_s
    next if tok.vocab.has_key?(text)
    tok.vocab[text] = tok.inv_vocab.size
    tok.inv_vocab << text
  end
  {OpenAIServer::Engine.new(net, tok, "fixture", 1024, ouro_thinking: thinking), tok}
end

private class ByteStreamTokenizer < SHAInet::BPETokenizer
  getter decoded = 0

  def decode(ids : Array(Int32)) : String
    @decoded += ids.size
    super
  end
end

private class PrefixNetwork < ScriptNetwork
  getter batches = [] of Int32
  getter cached_positions = 0
  getter saved = 0
  property? reject_restore = false

  def initialize
    super([21])
    self.use_kv_cache = true
  end

  def clear_cache!
    @cached_positions = 0
  end

  def run(input : Array(Int32), *, return_matrix : Bool, stealth : Bool = false) : SHAInet::SimpleMatrix
    @batches << input.size
    @cached_positions += input.size
    super
  end

  def snapshot_cache : SHAInet::Network::CacheSnapshot
    @saved = @cached_positions
    super
  end

  def restore_cache_snapshot!(snap : SHAInet::Network::CacheSnapshot) : Bool
    return false if reject_restore?
    @cached_positions = @saved
    true
  end
end

private class ScriptAgent < AgentDemo::Agent
  property reply : String = ""
  property? cancel_after_generation : Bool = false

  def prompt_with(message : AgentDemo::Message, images : SHAInet::Qwen4Images)
    @messages << message
    build_prompt(images)
  end

  def prefill_for_test(ids : Array(Int32), images : SHAInet::Qwen4Images? = nil)
    prefill(ids, images)
  end

  private def generate : Tuple(String, Array(Int32))
    AgentDemo.cancel! if @cancel_after_generation
    {@reply, [0]}
  end
end

private def streamed_response_for(pieces : Array(String), with_tool : Bool = false,
                                  cutoff : Bool = false) : Array(JSON::Any)
  tok = ScriptTokenizer.new([""] + pieces)
  script = (1..pieces.size).to_a.map(&.to_i32)
  script << 21 unless cutoff
  engine = OpenAIServer::Engine.new(ScriptNetwork.new(script), tok, "fixture", 10000)
  messages = [OpenAIServer::ChatMessage.new("user", "question")]
  sampling = OpenAIServer::Sampling.new(1.0, 1.0, 1, 0.0, 0.0)
  tools = with_tool ? [ToolProtocol::FunctionDef.new("read", "", nil)] : [] of ToolProtocol::FunctionDef
  rb = OpenAIResponses::Builder.new("fixture")
  events = [] of JSON::Any
  ev = OpenAIResponses::EventWriter.new do |s|
    events << JSON.parse(s.lines[1].sub("data: ", ""))
    nil
  end
  stream = OpenAIServer::ResponsesStream.new(rb, ev, false)
  gen = engine.generate(messages, pieces.size + (cutoff ? 0 : 1), sampling,
    QwenThinking.mode(nil, true), [] of String, nil, tools) { |piece| stream.feed(piece) }
  calls = gen.calls.map { |c| OpenAIResponses::OutputCall.new(c.id, c.name, ToolProtocol.arguments_json(c, tools.first?)) }
  stream.finish(gen, gen.text, calls)

  final = events.last["response"]
  output = final["output"].as_a
  done = events.select { |e| e["type"].as_s == "response.output_item.done" }
  added = events.select { |e| e["type"].as_s == "response.output_item.added" }
  done.map(&.["output_index"].as_i).should eq((0...output.size).to_a)
  added.map(&.["output_index"].as_i).should eq((0...output.size).to_a)
  done.map { |e| e["item"] }.should eq(output)
  deltas = events.select { |e| e["type"].as_s == "response.output_text.delta" }
  deltas.map(&.["delta"].as_s).join.should eq(gen.text)
  deltas.each { |e| e["output_index"].as_i.should eq(output.index { |item| item["type"].as_s == "message" }) }
  output.find! { |item| item["type"].as_s == "reasoning" }["summary"][0]["text"].as_s.should eq(gen.reasoning)
  events
end

describe "example tool and generation regressions" do
  it "keeps bare and fenced Qwen2 function arguments typed without streaming the JSON as prose" do
    entry = %({"name":"weather","arguments":{"city":"Lisbon","days":3,"units":["C"],"hourly":false}})
    wrapped = %({"type":"function","function":#{entry}})
    tools = [ToolProtocol::FunctionDef.new("weather", "", nil)]
    {entry, "```json\n[#{wrapped}]\n```", "[#{entry}]", "<tool_call>#{entry}</tool_call>"}.each do |raw|
      net = ScriptNetwork.new([1, 2, 21])
      net.qwen2 = SHAInet::Network::Qwen2Config.new(1024, raw.starts_with?('[') || raw.starts_with?('`'))
      tok = ScriptTokenizer.new(["", raw[0, 4], raw[4..]])
      engine = OpenAIServer::Engine.new(net, tok, "fixture", 1024)
      messages = [OpenAIServer::ChatMessage.new("user", "Weather in Lisbon")]
      sampling = OpenAIServer::Sampling.new(1.0, 1.0, 1, 0.0, 0.0)
      mode = engine.thinking_mode(nil, nil).as(QwenThinking::Mode)
      mode.enabled.should be_false
      streamed = ""
      gen = engine.generate(messages, 8, sampling, mode, [] of String, nil, tools) { |s| streamed += s }
      streamed.should be_empty
      gen.text.should be_empty
      gen.finish_reason.should eq("tool_calls")
      gen.calls.size.should eq(1)
      JSON.parse(ToolProtocol.arguments_json(gen.calls.first, tools.first)).should eq(JSON.parse(entry)["arguments"])
    end
  end

  it "rejects malformed, partial or undeclared Qwen2 calls without extracting JSON from prose" do
    tools = [ToolProtocol::FunctionDef.new("weather", "", nil)]
    entry = %({"name":"weather","arguments":{}})
    {"[#{entry},", "[#{entry},42]", "For example: #{entry}", "[]", %({"name":"other","arguments":{}}),
     "<tool_call>#{entry}</tool_call><tool_call>", "<think>#{entry}</think>"}.each do |raw|
      ToolProtocol.json_calls(raw, tools).should be_empty
    end
  end

  it "returns ordinary Ouro text as content without injecting Qwen reasoning or an empty thought" do
    engine, tok = recurrent_engine(false, [5, 2])
    messages = [OpenAIServer::ChatMessage.new("user", "Hi")]
    expected = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    tok.decode(engine.build_prompt(messages)).should eq(expected)
    engine.thinking_mode("high", true).as(QwenThinking::Mode).enabled.should be_false
    {"none", nil}.each do |effort|
      mode = engine.thinking_mode(effort, nil).as(QwenThinking::Mode)
      stream = ""
      gen = engine.generate(messages, 3, OpenAIServer.sampling(0.0, nil, nil, nil, nil), mode, [] of String, nil) { |s| stream += s }
      stream.should eq("A")
      gen.text.should eq("A")
      gen.reasoning.should be_empty
      gen.finish_reason.should eq("stop")
    end
  end

  it "opens Ouro-Thinking only on request and keeps a client system turn and assistant history intact" do
    engine, tok = recurrent_engine(false, [5, 4, 5, 2], thinking: true)
    messages = [OpenAIServer::ChatMessage.new("system", "Rules"), OpenAIServer::ChatMessage.new("assistant", "Hi")]
    plain = engine.build_prompt(messages)
    tok.decode(plain).should eq("<|im_start|>system\nRules<|im_end|>\n<|im_start|>assistant\nHi<|im_end|>\n<|im_start|>assistant\n")
    mode = engine.thinking_mode(nil, true).as(QwenThinking::Mode)
    engine.build_prompt(messages, mode: mode).should eq(plain + [3] + tok.encode("\n"))
    engine.thinking_mode("high", false).as(QwenThinking::Mode).enabled.should be_false
    gen = engine.generate(messages, 4, OpenAIServer.sampling(0.0, nil, nil, nil, nil), mode, [] of String, nil) { }
    gen.reasoning.should eq("A")
    gen.text.should eq("A")
  end

  it "uses native Huginn headers for past and new turns and stops before either end marker" do
    messages = [OpenAIServer::ChatMessage.new("user", " Hi "), OpenAIServer::ChatMessage.new("assistant", " OK ")]
    [3, 4].each do |stop|
      engine, tok = recurrent_engine(true, [5, stop, 5])
      expected = "<|begin_text|><|begin_header|>user<|end_header|>\n\nHi<|end_turn|>" \
                 "<|begin_header|>Huginn<|end_header|>\n\nOK<|end_turn|><|begin_header|>Huginn<|end_header|>\n\n"
      ids = engine.build_prompt(messages)
      tok.decode(ids).should eq(expected)
      ids.count(3).should eq(2)
      stream = ""
      mode = engine.thinking_mode(nil, nil).as(QwenThinking::Mode)
      gen = engine.generate(messages, 3, OpenAIServer.sampling(0.0, nil, nil, nil, nil), mode, [] of String, nil) { |s| stream += s }
      stream.should eq("A")
      gen.text.should eq("A")
      gen.completion_tokens.should eq(1)
      gen.finish_reason.should eq("stop")
    end
  end

  it "reuses only complete system slices after clear, preferring the live transcript on later turns" do
    old_slice = ENV["SHAINET_PREFILL_SLICE"]?
    old_cache = ENV["SHAINET_AGENT_SYSTEM_CACHE"]?
    workspace = AgentDemo.workspace
    begin
      ENV["SHAINET_PREFILL_SLICE"] = "512"
      ENV["SHAINET_AGENT_SYSTEM_CACHE"] = "1"
      net = PrefixNetwork.new
      agent = ScriptAgent.new(net, ScriptTokenizer.new([""]), [] of AgentDemo::Tool)
      user = AgentDemo::Message.new("user", "hello")
      prompt = agent.prompt_with(user, SHAInet::Qwen4Images.new)
      agent.prefill_for_test(prompt)
      net.saved.should be > 0
      (net.saved % 512).should eq(0)
      net.saved.should be < agent.overhead_tokens
      net.cached_positions.should eq(prompt.size)
      agent.prefill_for_test(prompt + [3, 4])
      net.batches.last.should eq(2)

      agent.reset
      net.batches.clear
      again = agent.prompt_with(user, SHAInet::Qwen4Images.new)
      again.should eq(prompt)
      agent.prefill_for_test(again)
      net.batches.sum.should eq(prompt.size - net.saved)
      net.cached_positions.should eq(prompt.size)

      agent.reset
      net.batches.clear
      AgentDemo.switch_workspace!(File.join(__DIR__, "..", "examples"))
      changed = agent.prompt_with(user, SHAInet::Qwen4Images.new)
      agent.prefill_for_test(changed)
      net.batches.sum.should eq(changed.size)

      agent.reset
      net.batches.clear
      net.reject_restore = true
      agent.prefill_for_test(changed)
      net.batches.sum.should eq(changed.size)
      net.cached_positions.should eq(changed.size)
    ensure
      AgentDemo.switch_workspace!(workspace)
      old_slice ? (ENV["SHAINET_PREFILL_SLICE"] = old_slice) : ENV.delete("SHAINET_PREFILL_SLICE")
      old_cache ? (ENV["SHAINET_AGENT_SYSTEM_CACHE"] = old_cache) : ENV.delete("SHAINET_AGENT_SYSTEM_CACHE")
    end
  end

  it "streams split byte tokens without leaking tool markup or losing UTF-8 boundaries" do
    tok = ByteStreamTokenizer.new
    tok.hf_mode = true
    tok.inv_vocab = Array.new(256) { |b| SHAInet::BPETokenizer.byte_to_unicode(b.to_u8).to_s }
    io = IO::Memory.new
    renderer = AgentDemo::StreamRenderer.new(io)
    ids = [] of Int32
    "ok \u{1f534} <tool_call>hidden</tool_call>done".each_byte do |b|
      ids << b.to_i
      renderer.feed_token(tok, ids)
      io.to_s.valid_encoding?.should be_true
    end
    renderer.finish
    tok.decoded.should eq(ids.size)
    io.to_s.should start_with("ok \u{1f534} ")
    io.to_s.should end_with("done")
    io.to_s.should_not contain("hidden")
    io.to_s.should_not contain("<tool")
    io.to_s.should_not contain('\u{fffd}')
  end

  it "scrubs invalid input without losing the following split character or final partial byte" do
    tok = SHAInet::BPETokenizer.new
    tok.hf_mode = true
    tok.inv_vocab = [Bytes[0xff, 0x61, 0xe2], Bytes[0x82, 0xac, 0x62, 0xf0]].map do |piece|
      String.build { |s| piece.each { |b| s << SHAInet::BPETokenizer.byte_to_unicode(b) } }
    end
    io = IO::Memory.new
    renderer = AgentDemo::StreamRenderer.new(io)
    renderer.feed_token(tok, [0])
    renderer.feed_token(tok, [0, 1])
    renderer.finish
    io.to_s.should eq(tok.decode([0, 1]).scrub)
  end

  it "frames image rows as vision tokens, counts them and forgets them on clear" do
    tok = ScriptTokenizer.new([""])
    tok.vocab["<|vision_start|>"] = 22
    tok.vocab["<|image_pad|>"] = 23
    tok.vocab["<|vision_end|>"] = 24
    agent = ScriptAgent.new(ScriptNetwork.new([21]), tok, [] of AgentDemo::Tool)
    baseline = agent.context_tokens
    image = SHAInet::Qwen4Image.new(2, 1, SHAInet::SimpleMatrix.new(2, 3))
    images = SHAInet::Qwen4Images.new
    prompt = agent.prompt_with(AgentDemo::Message.new("user", "what?", image: image), images)
    at = images.spans.keys.first
    prompt[at - 1, 4].should eq([22, 23, 23, 24])
    prompt.size.should eq(agent.context_tokens)
    agent.prompt_with(AgentDemo::Message.new("tool", "screenshot", image: image), images)
    images.spans.size.should eq(2)
    agent.reset
    agent.context_tokens.should eq(baseline)
  end

  it "parses quoted image paths without treating the question as command syntax" do
    AgentDemo::ImageInput.command(%(/image "my file.png" what's shown?)).should eq({"my file.png", "what's shown?"})
    AgentDemo::ImageInput.command("/image pic.jpg").should eq({"pic.jpg", "Describe this image."})
    expect_raises(ArgumentError) { AgentDemo::ImageInput.command("/image") }
  end

  it "scales screenshots to a bounded grid of merged patches" do
    AgentDemo::ImageInput.resize(640, 488).should eq({640, 480})
    w, h = AgentDemo::ImageInput.resize(3840, 2160)
    (w % 32 + h % 32).should eq(0)
    (w * h // 1024).should be <= SHAInet::Qwen4Vision::MAX_TOKENS
    (w / h).should be_close(16.0 / 9, 0.1)
  end

  it "streams the thought primer once and keeps reasoning, content, and call indices aligned" do
    with_content = streamed_response_for(["plan", "</think>\n\nanswer"])
    with_content.last["response"]["output"].as_a.map(&.["type"].as_s).should eq(["reasoning", "message"])
    with_content.last["response"]["output"][0]["summary"][0]["text"].should eq("plan")

    with_call = streamed_response_for(["plan", "</think>\n\n",
                                       "<tool_call><function=read></function></tool_call>"], with_tool: true)
    with_call.last["response"]["output"].as_a.map(&.["type"].as_s).should eq(["reasoning", "function_call"])

    cutoff = streamed_response_for(["unfinished thought"], cutoff: true)
    cutoff.last["type"].should eq("response.incomplete")
    cutoff.last["response"]["output"].as_a.map(&.["type"].as_s).should eq(["reasoning"])
  end

  it "ignores calls and truncation in closed or unfinished reasoning" do
    thought = "<think><tool_call><function=delete_file><parameter=path>demo.txt</parameter></function></tool_call></think>"
    real = "<tool_call><function=read_file><parameter=path>ok.txt</parameter></function></tool_call>"
    ToolProtocol.parse_calls(thought + real).map(&.name).should eq(["read_file"])
    AgentDemo.parse_tool_calls(thought).should be_empty
    ToolProtocol.truncated?("<think><tool_call>").should be_false
    ToolProtocol.parse_calls("<think><tool_call>#{real}").should be_empty
  end

  it "holds stop prefixes until safe and returns matching streamed and plain text" do
    tok = ScriptTokenizer.new(["", "answerST", "OP", "more"])
    net = ScriptNetwork.new([1, 2, 3])
    engine = OpenAIServer::Engine.new(net, tok, "fixture", 10000)
    messages = [OpenAIServer::ChatMessage.new("user", "question")]
    sampling = OpenAIServer::Sampling.new(1.0, 1.0, 1, 0.0, 0.0)
    mode = QwenThinking.mode(nil, false)
    streamed = ""
    generation = engine.generate(messages, 4, sampling, mode, ["STOP"], nil) { |piece| streamed += piece }
    generation.text.should eq("answer")
    streamed.should eq(generation.text)
    generation.finish_reason.should eq("stop")
    next_stream = ""
    generation = engine.generate(messages, 2, sampling, mode, ["STOP"], nil) { |piece| next_stream += piece }
    next_stream.should eq("answer")
    generation.text.should eq("answer")
  end

  it "flushes unmatched stop prefixes and incomplete UTF-8 only when safe" do
    tok = ScriptTokenizer.new(["", "answerS", "T", "uff", String.new(Bytes[0xF0, 0x9F]), String.new(Bytes[0x98, 0x80])])
    net = ScriptNetwork.new([1, 2, 3])
    engine = OpenAIServer::Engine.new(net, tok, "fixture", 10000)
    messages = [OpenAIServer::ChatMessage.new("user", "question")]
    sampling = OpenAIServer::Sampling.new(1.0, 1.0, 1, 0.0, 0.0)
    streamed = ""
    generation = engine.generate(messages, 3, sampling, QwenThinking.mode(nil, false), ["STOP", "START"], nil) { |s| streamed += s }
    streamed.should eq("answerSTuff")
    streamed.should eq(generation.text)

    net = ScriptNetwork.new([4, 5])
    engine = OpenAIServer::Engine.new(net, tok, "fixture", 10000)
    pieces = [] of String
    generation = engine.generate(messages, 2, sampling, QwenThinking.mode(nil, false), ["STOP"], nil) { |s| pieces << s }
    pieces.join.should eq("😀")
    generation.text.should eq("😀")
  end

  it "includes offered tools in context preflight and rejects nonpositive budgets" do
    tok = ScriptTokenizer.new([""])
    messages = [OpenAIServer::ChatMessage.new("user", "hello")]
    tools = [ToolProtocol::FunctionDef.new("do_stuff", "description", nil)]
    mode = QwenThinking.mode(nil, false)
    probe = OpenAIServer::Engine.new(ScriptNetwork.new([0]), tok, "fixture", 10000)
    plain_size = probe.build_prompt(messages, mode: mode).size
    engine = OpenAIServer::Engine.new(ScriptNetwork.new([0]), tok, "fixture", plain_size + 1)
    engine.context_error(messages, 2, mode).should be_nil
    engine.context_error(messages, 2, mode, tools).should_not be_nil
    engine.context_error(messages, 0, QwenThinking.mode(nil, false)).not_nil!.should contain("positive")
    OpenAIServer.sampling(0.0, nil, 40, nil, nil).top_k.should eq(1)
  end

  it "does not dispatch completed tool calls from cancelled generations or after cancellation" do
    tok = ScriptTokenizer.new([""])
    executed = [] of String
    first = AgentDemo::Tool.new("first", "", [] of AgentDemo::ToolParam) do |_args|
      executed << "first"
      AgentDemo.cancel!
      "ok"
    end
    second = AgentDemo::Tool.new("second", "", [] of AgentDemo::ToolParam) do |_args|
      executed << "second"
      "ok"
    end
    agent = ScriptAgent.new(ScriptNetwork.new([0]), tok, [first, second])
    agent.reply = "<tool_call><function=first></function></tool_call><tool_call><function=second></function></tool_call>"
    begin
      agent.cancel_after_generation = true
      agent.chat("test")
      executed.should be_empty
      AgentDemo.clear_cancel!
      agent.cancel_after_generation = false
      agent.chat("test again")
      executed.should eq(["first"])
    ensure
      AgentDemo.clear_cancel!
    end
  end
end
