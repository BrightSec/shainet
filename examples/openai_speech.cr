require "json"

# POST /v1/audio/speech for the OpenAI-compatible server: request validation and response encoding,
# kept apart from the server so it can be specced without loading a model.
#
# Request fields, as OpenAI's:
#   input            text to speak (required, at most 4096 characters)
#   voice            a built-in speaker of the loaded model, case-insensitive (required)
#   response_format  "wav" (default here; OpenAI's default mp3 needs an encoder this server lacks) or
#                    "pcm" (raw 16-bit signed little-endian mono at the model's 24 kHz, as OpenAI's)
#   speed            only 1.0: the model has no rate control
#   instructions     speaking-style instruction; the 0.6B models ignore it, as the reference does. On a
#                    VoiceDesign model it is the voice itself ("an old man with a raspy voice"), and
#                    `voice` stands in for it when absent
#   model            echoed in logs only; there is one speech model per server
# Plus one field OpenAI does not have:
#   language         "auto" (default) or a language the model lists, e.g. "english", "chinese"
module OpenAISpeech
  MAX_INPUT = 4096
  FORMATS   = {"wav" => "audio/wav", "pcm" => "audio/pcm"}

  class RequestError < Exception
  end

  record Request, input : String, voice : String, format : String, language : String,
    instructions : String?, model : String?

  # Parse and validate a request body against the loaded model's speakers and languages.
  #
  # A VoiceDesign model (`design`) has no speakers: the voice is described in words. The description is
  # `instructions`, or `voice` when that is all a client lets you set (many only expose a voice field),
  # and the returned voice is "". One of the two is required.
  def self.parse(body : String, speakers : Array(String), languages : Array(String),
                 design : Bool = false) : Request
    rq = begin
      JSON.parse(body)
    rescue ex : JSON::ParseException
      raise RequestError.new("Invalid request body: #{ex.message}")
    end
    raise RequestError.new("Request body must be a JSON object.") unless rq.as_h?

    input = rq["input"]?.try(&.as_s?) || raise RequestError.new("'input' is required and must be a string.")
    raise RequestError.new("'input' must not be empty.") if input.strip.empty?
    raise RequestError.new("'input' is #{input.size} characters; the limit is #{MAX_INPUT}.") if input.size > MAX_INPUT

    voice = rq["voice"]?.try { |v| v.as_s? || v.as_h?.try { |h| h["id"]?.try(&.as_s?) } }
    instructions = rq["instructions"]?.try(&.as_s?).presence
    if design
      instructions ||= voice.presence
      unless instructions
        raise RequestError.new("This is a voice-design model: describe the voice in 'instructions' " \
                               "(or 'voice'), e.g. \"an old man with a deep, raspy voice\".")
      end
      voice = ""
    else
      raise RequestError.new("'voice' is required. Voices: #{speakers.join(", ")}.") unless voice
      voice = voice.downcase
      unless speakers.includes?(voice)
        raise RequestError.new("Unknown voice '#{voice}'. Voices: #{speakers.join(", ")}.")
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

    Request.new(input, voice, format, language, instructions, rq["model"]?.try(&.as_s?))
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

  # GET /v1/audio/voices (not an OpenAI route): the loaded model's speakers and languages.
  def self.voices_json(model : String, speakers : Array(String), languages : Array(String)) : String
    JSON.build do |j|
      j.object do
        j.field "model", model
        j.field "voices", speakers
        j.field "languages", ["auto"] + languages
      end
    end
  end
end
