require "json"
require "base64"

# POST /v1/audio/speech for the OpenAI-compatible server: request validation and response encoding,
# kept apart from the server so it can be specced without loading a model.
#
# Request fields, as OpenAI's:
#   input            text to speak (required, at most 4096 characters)
#   voice            a built-in speaker of the loaded model, case-insensitive (required). On a Base model,
#                    the name of a voice saved with POST /v1/audio/voices
#   response_format  "wav" (default here; OpenAI's default mp3 needs an encoder this server lacks) or
#                    "pcm" (raw 16-bit signed little-endian mono at the model's 24 kHz, as OpenAI's)
#   speed            only 1.0: the model has no rate control
#   instructions     speaking-style instruction; the 0.6B models ignore it, as the reference does. On a
#                    VoiceDesign model it is the voice itself ("an old man with a raspy voice"), and a
#                    several-word `voice` stands in for it when absent
#   model            a loaded model's name or kind picks it (see route); other names are ignored
# Plus fields OpenAI does not have:
#   language         "auto" (default) or a language the model lists, e.g. "english", "chinese"
#   seed             sampling seed, for a repeatable take
#   cfg_scale        Breeze guidance strength for an instruction (default 4 with one, else 1)
#
# Breeze TTS 2 takes inline vocal events in `input`: (sigh), (laugh), (cough), (clears throat).
module OpenAISpeech
  MAX_INPUT = 4096
  FORMATS   = {"wav" => "audio/wav", "pcm" => "audio/pcm"}

  class RequestError < Exception
  end

  record Request, input : String, voice : String, format : String, language : String,
    instructions : String?, model : String?, seed : UInt64? = nil, cfg_scale : Float64? = nil

  # Parse and validate a request body against the loaded model's speakers and languages.
  #
  # A VoiceDesign model (`design`) has no speakers: the voice is described in words. The description is
  # `instructions`, or `voice` when that is all a client lets you set (many only expose a voice field),
  # and the returned voice is "". One of the two is required.
  #
  # On a Base model (`clone`), `speakers` is the list of saved voices.
  #
  # Breeze (`free`) takes any of: a saved voice (clone), a description in `instructions` (design, or
  # with a saved voice, direction), or neither (its default voice). A several-word `voice` is read as
  # the description, as for VoiceDesign.
  def self.parse(body : String, speakers : Array(String), languages : Array(String),
                 design : Bool = false, clone : Bool = false, free : Bool = false) : Request
    rq = begin
      JSON.parse(body)
    rescue ex : JSON::ParseException
      raise RequestError.new("Invalid request body: #{ex.message}")
    end
    raise RequestError.new("Request body must be a JSON object.") unless rq.as_h?

    input = rq["input"]?.try(&.as_s?) || raise RequestError.new("'input' is required and must be a string.")
    raise RequestError.new("'input' must not be empty.") if input.strip.empty?
    raise RequestError.new("'input' is #{input.size} characters; the limit is #{MAX_INPUT}.") if input.size > MAX_INPUT

    voice = rq["voice"]?.try { |v| v.as_s? || v.as_h?.try(&.["id"]?.try(&.as_s?)) }
    instructions = rq["instructions"]?.try(&.as_s?).presence
    if free
      if description?(voice)
        instructions ||= voice
        voice = nil
      end
      voice = voice.try(&.downcase).presence
      if voice && !speakers.includes?(voice)
        listed = speakers.empty? ? "none yet" : speakers.join(", ")
        raise RequestError.new("Unknown voice '#{voice}'. Saved voices: #{listed}. Create one with POST /v1/audio/voices, " \
                               "describe one in 'instructions', or leave 'voice' out for the default voice.")
      end
      voice ||= ""
    elsif design
      instructions ||= voice if description?(voice)
      unless instructions
        raise RequestError.new("This is a voice-design model: describe the voice in 'instructions' " \
                               "(or 'voice'), e.g. \"an old man with a deep, raspy voice\".")
      end
      voice = ""
    else
      listed = speakers.empty? ? "none yet" : speakers.join(", ")
      hint = clone ? " Create one with POST /v1/audio/voices." : ""
      raise RequestError.new("'voice' is required. Voices: #{listed}.#{hint}") unless voice
      voice = voice.downcase
      unless speakers.includes?(voice)
        raise RequestError.new("Unknown voice '#{voice}'. Voices: #{listed}.#{hint}")
      end
    end

    format = (rq["response_format"]?.try(&.as_s?) || "wav").downcase
    unless FORMATS.has_key?(format)
      raise RequestError.new("Unsupported response_format '#{format}'. Supported: #{FORMATS.keys.join(", ")}.")
    end

    if speed = rq["speed"]?
      s = speed.as_f? || speed.as_i?.try(&.to_f)
      raise RequestError.new("'speed' must be a number.") unless s
      raise RequestError.new("'speed' #{s} is not supported; this model speaks at 1.0 only.") unless s == 1.0
    end

    language = (rq["language"]?.try(&.as_s?) || "auto").downcase
    unless language == "auto" || languages.includes?(language)
      raise RequestError.new("Unknown language '#{language}'. Languages: auto, #{languages.join(", ")}.")
    end

    if (sf = rq["stream_format"]?.try(&.as_s?)) && sf != "audio"
      raise RequestError.new("stream_format '#{sf}' is not supported; the audio is returned whole.")
    end

    seed = rq["seed"]?.try(&.as_i64?.try(&.to_u64!))
    cfg = rq["cfg_scale"]?.try { |c| c.as_f? || c.as_i?.try(&.to_f) }
    if cfg && !(cfg > 0 && cfg <= 20)
      raise RequestError.new("'cfg_scale' must be in (0, 20].")
    end
    Request.new(input, voice, format, language, instructions, rq["model"]?.try(&.as_s?), seed, cfg)
  end

  # A `voice` counts as a voice description only when it is several words: a single word ("alloy", a
  # mistyped name) is a voice name, and naming an unknown voice should fail, not be read as a
  # one-word description.
  def self.description?(voice : String?) : Bool
    !!voice.try(&.strip.includes?(' '))
  end

  # Saved voice names: they become file names, so nothing that could leave the voices directory.
  VOICE_NAME = /\A[a-z0-9][a-z0-9_-]{0,63}\z/
  # Reference clips past this are refused: the ICL prompt grows by one row per 80 ms of audio, and
  # Qwen recommends a few seconds of clean speech anyway.
  MAX_REF_SECONDS = 30
  MAX_REF_BYTES   = 16 * 1024 * 1024

  record VoiceCreate, name : String, audio : Bytes, text : String?

  # POST /v1/audio/voices (not an OpenAI route) on a Base model: {name, audio (base64 WAV), text
  # (the clip's transcript; omit for an x-vector-only voice)}.
  def self.parse_voice_create(body : String) : VoiceCreate
    rq = begin
      JSON.parse(body)
    rescue ex : JSON::ParseException
      raise RequestError.new("Invalid request body: #{ex.message}")
    end
    raise RequestError.new("Request body must be a JSON object.") unless rq.as_h?
    name = rq["name"]?.try(&.as_s?).try(&.downcase) || raise RequestError.new("'name' is required.")
    unless VOICE_NAME.matches?(name)
      raise RequestError.new("'name' must be 1-64 characters of a-z, 0-9, '_' or '-', starting with a letter or digit.")
    end
    b64 = rq["audio"]?.try(&.as_s?) || raise RequestError.new("'audio' is required: a base64-encoded WAV clip of the voice.")
    b64 = b64.sub(/\Adata:[^,]*,/, "") # accept a data: URL too
    raise RequestError.new("'audio' is larger than #{MAX_REF_BYTES // (1024 * 1024)} MB.") if b64.bytesize > MAX_REF_BYTES * 4 // 3 + 4
    audio = begin
      Base64.decode(b64)
    rescue ex : Base64::Error
      raise RequestError.new("'audio' is not valid base64: #{ex.message}")
    end
    VoiceCreate.new(name, audio, rq["text"]?.try(&.as_s?).presence)
  end

  # What routing needs to know about one loaded speech model. `kind` is its tts_model_type
  # ("custom_voice", "voice_design" or "base"); `voices` its built-in speakers or saved voices.
  record ModelInfo, name : String, kind : String, voices : Array(String)

  # Which loaded model serves a speech request, when several are loaded (say a VoiceDesign model and
  # a Base model side by side):
  #   1. `model` naming a loaded model, or one of the kinds ("base", "voice_design", "custom_voice")
  #   2. a `voice` that a CustomVoice, Base or Breeze model knows (a built-in speaker or a saved voice)
  #   3. a VoiceDesign or Breeze model, when there is a description (`instructions`, or `voice` as the
  #      description)
  #   4. a Breeze model, when there is no voice at all (its default voice)
  # Anything else is an error that lists every voice and says a description works too. Other model
  # names ("tts-1", the name a client was configured with) are ignored.
  def self.route(body : String, models : Array(ModelInfo)) : Int32
    raise RequestError.new("No speech model loaded.") if models.empty?
    rq = JSON.parse(body) rescue return 0 # parse reports the syntax error with the chosen model
    return 0 unless rq.as_h?
    if m = rq["model"]?.try(&.as_s?).try(&.downcase)
      if i = models.index { |x| x.name.downcase == m || x.kind == m }
        return i
      end
    end
    voice = rq["voice"]?.try { |v| v.as_s? || v.as_h?.try(&.["id"]?.try(&.as_s?)) }.try(&.downcase)
    if voice && (i = models.index { |x| x.kind != "voice_design" && x.voices.includes?(voice) })
      return i
    end
    described = rq["instructions"]?.try(&.as_s?).presence || (voice if description?(voice))
    if described && (i = models.index { |x| x.kind == "voice_design" || x.kind == "breeze" })
      return i
    end
    if voice.nil? && !described && (i = models.index { |x| x.kind == "breeze" })
      return i
    end
    return 0 if models.size == 1
    known = models.flat_map(&.voices).uniq!.sort!
    listed = known.empty? ? "none yet" : known.join(", ")
    design = models.any? { |x| x.kind == "voice_design" || x.kind == "breeze" } ? ", or describe one in 'instructions'" : ""
    raise RequestError.new(voice ? "Unknown voice '#{voice}'. Voices: #{listed}#{design}." : "'voice' is required. Voices: #{listed}#{design}.")
  end

  record VoiceDesign, name : String, description : String, text : String, language : String, seed : UInt64?

  # The sentence a designed voice speaks when none is given: long enough (about 5 s) for a good
  # clone, plain enough that the delivery comes from the description rather than the words.
  DESIGN_TEXT = "I have walked a long road to get here, and there is much I could tell you, if you have the time to listen."

  # POST /v1/audio/voices without audio: {name, description, text?, language?, seed?}. The designer
  # speaks `text` in the described voice and the Base model clones that clip.
  def self.parse_voice_design(body : String) : VoiceDesign
    rq = JSON.parse(body) rescue raise RequestError.new("Invalid request body.")
    raise RequestError.new("Request body must be a JSON object.") unless rq.as_h?
    name = rq["name"]?.try(&.as_s?).try(&.downcase) || raise RequestError.new("'name' is required.")
    unless VOICE_NAME.matches?(name)
      raise RequestError.new("'name' must be 1-64 characters of a-z, 0-9, '_' or '-', starting with a letter or digit.")
    end
    desc = rq["description"]?.try(&.as_s?).presence || raise RequestError.new("'description' (or 'audio') is required.")
    text = rq["text"]?.try(&.as_s?).presence || DESIGN_TEXT
    raise RequestError.new("'text' is #{text.size} characters; keep the sample line under 500.") if text.size > 500
    seed = rq["seed"]?.try(&.as_i64?.try(&.to_u64!))
    VoiceDesign.new(name, desc, text, (rq["language"]?.try(&.as_s?) || "auto").downcase, seed)
  end

  # A voice-creation body carries either audio (clone a clip) or a description (design, then clone).
  def self.design_request?(body : String) : Bool
    rq = JSON.parse(body) rescue return false
    !!(rq.as_h? && rq["audio"]?.nil? && rq["description"]?)
  end

  def self.error_json(message : String, type : String = "invalid_request_error") : String
    {error: {message: message, type: type}}.to_json
  end

  def self.content_type(format : String) : String
    FORMATS[format]
  end

  # Raw 16-bit signed little-endian samples: OpenAI's "pcm" format.
  def self.pcm16(samples : Array(Float32)) : Bytes
    io = IO::Memory.new(samples.size * 2)
    samples.each { |s| io.write_bytes((s.clamp(-1.0_f32, 1.0_f32) * 32767.0_f32).round.to_i16, IO::ByteFormat::LittleEndian) }
    io.to_slice
  end

  # GET /v1/audio/voices (not an OpenAI route): every voice a request can name, per model too, the
  # languages, and whether a description works as a voice (a VoiceDesign model is loaded).
  def self.voices_json(models : Array(ModelInfo), languages : Array(String)) : String
    JSON.build do |j|
      j.object do
        j.field "voices", models.flat_map(&.voices).uniq!.sort!
        j.field "design", models.any? { |m| m.kind == "voice_design" || m.kind == "breeze" }
        j.field "languages", ["auto"] + languages
        j.field "models" do
          j.array do
            models.each do |m|
              j.object do
                j.field "name", m.name
                j.field "kind", m.kind
                j.field "voices", m.voices
              end
            end
          end
        end
      end
    end
  end
end
