require "spec"
require "../examples/openai_speech"

private SPEAKERS    = ["aiden", "ryan", "vivian"]
private LANGUAGES   = ["chinese", "english"]
private NO_SPEAKERS = [] of String

private def parse(body : String) : OpenAISpeech::Request
  OpenAISpeech.parse(body, SPEAKERS, LANGUAGES)
end

private def rejects(body : String, message : String)
  ex = expect_raises(OpenAISpeech::RequestError) { parse(body) }
  ex.message.to_s.should contain(message)
end

describe OpenAISpeech do
  it "parses an OpenAI speech request with defaults" do
    r = parse(%({"model":"tts-1","input":"Hello there.","voice":"Ryan"}))
    r.input.should eq("Hello there.")
    r.voice.should eq("ryan")
    r.format.should eq("wav")
    r.language.should eq("auto")
    r.instructions.should be_nil
    r.model.should eq("tts-1")
  end

  it "accepts pcm, a language, speed 1, instructions and the object form of voice" do
    r = parse(%({"input":"x","voice":{"id":"vivian"},"response_format":"PCM","language":"English","speed":1,"instructions":"calm"}))
    r.voice.should eq("vivian")
    r.format.should eq("pcm")
    r.language.should eq("english")
    r.instructions.should eq("calm")
    OpenAISpeech.content_type(r.format).should eq("audio/pcm")
  end

  it "rejects what it cannot serve, naming the alternatives" do
    rejects(%({"voice":"ryan"}), "'input' is required")
    rejects(%({"input":"  ","voice":"ryan"}), "must not be empty")
    rejects(%({"input":"#{"a" * 4097}","voice":"ryan"}), "limit is 4096")
    rejects(%({"input":"hi"}), "Voices: aiden, ryan, vivian")
    rejects(%({"input":"hi","voice":"alloy"}), "Unknown voice 'alloy'")
    rejects(%({"input":"hi","voice":"ryan","response_format":"mp3"}), "Supported: wav, pcm")
    rejects(%({"input":"hi","voice":"ryan","speed":1.5}), "1.0 only")
    rejects(%({"input":"hi","voice":"ryan","language":"klingon"}), "Languages: auto, chinese, english")
    rejects(%({"input":"hi","voice":"ryan","stream_format":"sse"}), "not supported")
    rejects(%([1, 2]), "JSON object")
    rejects(%({bad), "Invalid request body")
  end

  it "takes a voice-design description from instructions, or from voice when that is all a client sends" do
    r = OpenAISpeech.parse(%({"input":"x","voice":"ignored","instructions":"an old raspy man"}), NO_SPEAKERS, LANGUAGES, design: true)
    r.voice.should eq("")
    r.instructions.should eq("an old raspy man")
    r = OpenAISpeech.parse(%({"input":"x","voice":"a booming warlord"}), NO_SPEAKERS, LANGUAGES, design: true)
    r.instructions.should eq("a booming warlord")
    ex = expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse(%({"input":"x"}), NO_SPEAKERS, LANGUAGES, design: true) }
    ex.message.to_s.should contain("describe the voice")
  end

  it "lists saved voices for a Base model and points at voice creation" do
    ex = expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse(%({"input":"x","voice":"hermit"}), NO_SPEAKERS, LANGUAGES, clone: true) }
    ex.message.to_s.should contain("none yet")
    ex.message.to_s.should contain("POST /v1/audio/voices")
    OpenAISpeech.parse(%({"input":"x","voice":"Hermit"}), ["hermit"], LANGUAGES, clone: true).voice.should eq("hermit")
  end

  it "parses a voice-creation request and refuses unsafe names" do
    v = OpenAISpeech.parse_voice_create(%({"name":"Old_Hermit","audio":"data:audio/wav;base64,UklGRg==","text":"hi"}))
    v.name.should eq("old_hermit")
    String.new(v.audio).should eq("RIFF")
    v.text.should eq("hi")
    OpenAISpeech.parse_voice_create(%({"name":"a","audio":"UklGRg=="})).text.should be_nil
    ["../etc", "a/b", "", ".hidden", "x" * 65].each do |bad|
      expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse_voice_create(%({"name":#{bad.to_json},"audio":"UklGRg=="})) }
    end
    expect_raises(OpenAISpeech::RequestError, /required/) { OpenAISpeech.parse_voice_create(%({"name":"a"})) }
  end

  it "encodes pcm as clamped 16-bit little-endian samples" do
    b = OpenAISpeech.pcm16([0.0_f32, 1.0_f32, -2.0_f32])
    b.size.should eq(6)
    (0...3).map { |i| IO::ByteFormat::LittleEndian.decode(Int16, b[2 * i, 2]) }.should eq([0, 32767, -32767])
  end

  it "lists voices and languages across models" do
    models = [OpenAISpeech::ModelInfo.new("vd", "voice_design", NO_SPEAKERS),
              OpenAISpeech::ModelInfo.new("base", "base", ["witch", "hermit"])]
    j = JSON.parse(OpenAISpeech.voices_json(models, LANGUAGES))
    j["voices"].as_a.map(&.as_s).should eq(["hermit", "witch"])
    j["design"].as_bool.should be_true
    j["languages"].as_a.first.as_s.should eq("auto")
    j["models"].as_a.map(&.["kind"].as_s).should eq(["voice_design", "base"])
  end

  it "routes a request to the model that can serve it" do
    models = [OpenAISpeech::ModelInfo.new("1.7b-voicedesign", "voice_design", NO_SPEAKERS),
              OpenAISpeech::ModelInfo.new("1.7b-base", "base", ["hermit"]),
              OpenAISpeech::ModelInfo.new("0.6b-customvoice", "custom_voice", ["ryan", "vivian"])]
    OpenAISpeech.route(%({"input":"x","voice":"hermit"}), models).should eq(1)
    OpenAISpeech.route(%({"input":"x","voice":"Ryan"}), models).should eq(2)
    OpenAISpeech.route(%({"input":"x","instructions":"an old raspy man"}), models).should eq(0)
    OpenAISpeech.route(%({"input":"x","voice":"an old raspy man"}), models).should eq(0)
    OpenAISpeech.route(%({"input":"x","model":"base","voice":"hermit"}), models).should eq(1)
    OpenAISpeech.route(%({"input":"x","model":"1.7B-VoiceDesign","instructions":"a voice"}), models).should eq(0)
    # A client's own model name ("tts-1") does not pin anything.
    OpenAISpeech.route(%({"input":"x","model":"tts-1","voice":"vivian"}), models).should eq(2)
    ex = expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.route(%({"input":"x","voice":"nobody"}), models) }
    ex.message.to_s.should contain("Unknown voice 'nobody'")
    ex.message.to_s.should contain("hermit, ryan, vivian")
    ex.message.to_s.should contain("describe one in 'instructions'")
  end

  it "does not read a one-word voice as a description" do
    ex = expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse(%({"input":"x","voice":"nobody"}), NO_SPEAKERS, LANGUAGES, design: true) }
    ex.message.to_s.should contain("describe the voice")
  end

  it "routes Breeze requests: saved voices, descriptions and the default voice" do
    models = [OpenAISpeech::ModelInfo.new("breeze-tts-2", "breeze", ["hermit"])]
    OpenAISpeech.route(%({"input":"x"}), models).should eq(0)
    both = [OpenAISpeech::ModelInfo.new("0.6b-customvoice", "custom_voice", ["ryan"]),
            OpenAISpeech::ModelInfo.new("breeze-tts-2", "breeze", ["hermit"])]
    OpenAISpeech.route(%({"input":"x"}), both).should eq(1)
    OpenAISpeech.route(%({"input":"x","voice":"ryan"}), both).should eq(0)
    OpenAISpeech.route(%({"input":"x","voice":"hermit","instructions":"angrily"}), both).should eq(1)
    OpenAISpeech.route(%({"input":"x","instructions":"an old raspy man"}), both).should eq(1)
  end

  it "parses Breeze requests with optional voice, description, seed and guidance" do
    r = OpenAISpeech.parse(%({"input":"(sigh) Hi.","seed":7}), ["hermit"], LANGUAGES, free: true)
    r.voice.should eq("")
    r.instructions.should be_nil
    r.seed.should eq(7_u64)
    r = OpenAISpeech.parse(%({"input":"x","voice":"an old raspy man","cfg_scale":3}), ["hermit"], LANGUAGES, free: true)
    r.voice.should eq("")
    r.instructions.should eq("an old raspy man")
    r.cfg_scale.should eq(3.0)
    r = OpenAISpeech.parse(%({"input":"x","voice":"Hermit","instructions":"angrily"}), ["hermit"], LANGUAGES, free: true)
    r.voice.should eq("hermit")
    r.instructions.should eq("angrily")
    ex = expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse(%({"input":"x","voice":"nobody"}), ["hermit"], LANGUAGES, free: true) }
    ex.message.to_s.should contain("leave 'voice' out")
    expect_raises(OpenAISpeech::RequestError, /cfg_scale/) { OpenAISpeech.parse(%({"input":"x","cfg_scale":0}), NO_SPEAKERS, LANGUAGES, free: true) }
  end

  it "parses a voice design request with defaults" do
    OpenAISpeech.design_request?(%({"name":"a","description":"an old man"})).should be_true
    OpenAISpeech.design_request?(%({"name":"a","audio":"UklGRg==","description":"x"})).should be_false
    d = OpenAISpeech.parse_voice_design(%({"name":"Hermit","description":"an old man","seed":3}))
    d.name.should eq("hermit")
    d.text.should eq(OpenAISpeech::DESIGN_TEXT)
    d.language.should eq("auto")
    d.seed.should eq(3_u64)
    expect_raises(OpenAISpeech::RequestError, /description/) { OpenAISpeech.parse_voice_design(%({"name":"a"})) }
    expect_raises(OpenAISpeech::RequestError) { OpenAISpeech.parse_voice_design(%({"name":"../x","description":"y"})) }
  end
end
