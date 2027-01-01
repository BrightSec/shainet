require "json"

# Translation between the OpenAI tool-calling wire format and the XML dialect Qwen3-style models
# actually emit.
#
# Kept separate from both examples/agent.cr and examples/openai_server.cr because both need it and the
# parsing half has already cost real debugging: a tool call that is syntactically complete but
# TRUNCATED looks exactly like a turn with no call at all, and the difference decides whether the loop
# runs a tool or prints a preamble as the final answer. One copy, one set of fixes.
module ToolProtocol
  # A function the model may call, as an OpenAI client declares it.
  #
  # `parameters` is kept as raw JSON rather than parsed into a schema type: clients send arbitrary
  # JSON Schema, only the property names and descriptions are needed to build the prompt, and
  # re-serializing a partially-understood schema would silently drop whatever this code does not model.
  record FunctionDef, name : String, description : String, parameters : JSON::Any?

  # A call the model emitted.
  record Call, id : String, name : String, args : Hash(String, String), json_args : String? = nil

  # Qwen2.5 may omit the wrapper; Hammer can put its entire array in a
  # code fence. Never mine prose for JSON or accept part of a broken list.
  def self.json_calls(text : String, tools : Array(FunctionDef)) : Array(Call)
    text = without_reasoning(text).strip
    return [] of Call if truncated?(text)
    entries = if text.includes?("<tool_call>")
                text.scan(/<tool_call>(.*?)<\/tool_call>/m).map { |match| JSON.parse(match[1]) }
              else
                if fence = text.match(/\A```(?:json)?\s*\n(.*?)\n```\z/im)
                  text = fence[1]
                end
                parsed = JSON.parse(text)
                parsed.as_a? || [parsed]
              end
    entries.map_with_index do |entry, i|
      if entry.as_h["type"]?.try(&.as_s?) == "function"
        entry = entry.as_h["function"]? || return [] of Call
      end
      name = entry.as_h["name"]?.try(&.as_s?)
      return [] of Call unless name && tools.any? { |tool| tool.name == name }
      args = entry.as_h["arguments"]?.try(&.as_h?)
      return [] of Call unless args
      Call.new("call_#{i + 1}_#{name}", name, args.transform_values { |v| v.as_s? || v.to_json }, args.to_json)
    end
  rescue JSON::ParseException | TypeCastError
    [] of Call
  end

  # Render the tool list in the format the model was trained on.
  #
  # Qwen3-Coder models are trained on this XML dialect, not on JSON function blocks, so a client's
  # JSON Schema is translated rather than passed through. Only names, types and descriptions survive
  # the translation, which is what the model acts on; constraints like enum or minimum are advisory in
  # the prompt at best and are left in the description where the client put them.
  def self.render_tools(tools : Array(FunctionDef)) : String
    String.build do |s|
      s << "# Tools\n\nYou have access to the following functions:\n\n<tools>"
      tools.each do |t|
        s << "\n<function>\n<name>" << t.name << "</name>"
        s << "\n<description>" << t.description << "</description>\n<parameters>"
        each_param(t) do |pname, ptype, pdesc, required|
          s << "\n<parameter>\n<name>" << pname << "</name>\n<type>" << ptype << "</type>"
          s << "\n<description>" << pdesc
          s << " (required)" if required
          s << "</description>\n</parameter>"
        end
        s << "\n</parameters>\n</function>"
      end
      s << "\n</tools>"
      s << "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
      s << "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
      s << "</parameter>\n</function>\n</tool_call>\n\n"
      s << "<IMPORTANT>\n- Function calls MUST be wrapped in <tool_call></tool_call> with an inner"
      s << " <function=...></function> block.\n- Provide any reasoning BEFORE the call, never after.\n"
      s << "- If no function is needed, just answer normally.\n</IMPORTANT>"
    end
  end

  # Qwen4's tool block, exactly as its chat template renders it: one JSON object per function inside
  # <tools>, serialized the way the template's tojson does (", " and ": " separators, keys in order).
  def self.render_tools_qwen4(tools : Array(FunctionDef)) : String
    String.build do |s|
      s << "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
      s << "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
      tools.each do |t|
        s << %({"type": "function", "function": {"name": ) << t.name.to_json
        s << %(, "description": ) << t.description.to_json
        if params = t.parameters
          s << %(, "parameters": )
          py_json(params, s)
        end
        s << "}}\n"
      end
      s << "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
      s << "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n"
      s << "</parameter>\n</function>\n</tool_call>"
    end
  end

  # JSON with Python json.dumps' default separators, which is what Jinja's tojson writes.
  def self.py_json(v : JSON::Any, io : IO) : Nil
    if h = v.as_h?
      io << '{'
      h.each_with_index do |(k, x), i|
        io << ", " if i > 0
        io << k.to_json << ": "
        py_json(x, io)
      end
      io << '}'
    elsif a = v.as_a?
      io << '['
      a.each_with_index do |x, i|
        io << ", " if i > 0
        py_json(x, io)
      end
      io << ']'
    else
      io << v.to_json
    end
  end

  # Walk a JSON Schema's properties. Tolerates a missing or malformed schema by yielding nothing, since
  # a client is free to declare a function that takes no arguments.
  private def self.each_param(t : FunctionDef, &)
    params = t.parameters
    return unless params
    props = params["properties"]?
    return unless props
    required = (params["required"]?.try(&.as_a?) || [] of JSON::Any).compact_map(&.as_s?).to_set
    props.as_h?.try &.each do |name, spec|
      h = spec.as_h?
      next unless h
      yield name,
        (h["type"]?.try(&.as_s?) || "string"),
        (h["description"]?.try(&.as_s?) || ""),
        required.includes?(name)
    end
  end

  # Instruct the model to call one specific function, for a client that sets
  # tool_choice: {type: "function", function: {name: ...}}.
  #
  # The model has no notion of a forced call, so this is a prompt-level instruction rather than a
  # decoding constraint -- it is strong but not a guarantee. It matters that it exists at all: a client
  # may use a forced call as its way of extracting a final structured answer, and silently treating
  # that as "auto" turns a required result into an optional one.
  def self.render_forced_choice(name : String) : String
    "\n\n<REQUIRED>\nYou MUST call the function `#{name}` now, with no prose before or after it.\n" \
    "</REQUIRED>"
  end

  # Parse the model's XML calls. Returns them in emission order.
  def self.parse_calls(text : String) : Array(Call)
    text = without_reasoning(text.scrub)
    calls = [] of Call
    i = 0
    text.scan(/<tool_call>(.*?)<\/tool_call>/m) do |m|
      body = m[1]
      fmatch = body.match(/<function=([^>\s]+)>(.*)/m)
      next unless fmatch
      name = fmatch[1].strip
      next if name.empty? || name == "none" # placeholder the model emits when it means "no call"
      args = {} of String => String
      fmatch[2].scan(/<parameter=([^>\s]+)>\n?(.*?)\n?<\/parameter>/m) do |pm|
        args[pm[1].strip] = pm[2]
      end
      i += 1
      calls << Call.new("call_#{i}_#{name}", name, args)
    end
    calls
  end

  # True when a call was opened and never closed.
  #
  # Counting tags rather than guessing from prose. An earlier attempt inferred truncation from phrases
  # like "let's" or "I'll", passed sixteen hand-written cases, and then failed on the real input --
  # the model had put its preamble inside <think>, so after stripping that the visible text BEGAN with
  # <tool_call> and no prose heuristic could see anything wrong.
  def self.truncated?(text : String) : Bool
    visible = without_reasoning(text.scrub)
    visible.split("<tool_call>").size > visible.split("</tool_call>").size
  end

  def self.without_reasoning(text : String) : String
    text.gsub(/<think>.*?(?:<\/think>|\z)/m, "")
  end

  # Turn parsed arguments into the JSON object string an OpenAI client expects in
  # `tool_calls[].function.arguments`, which it will JSON.parse.
  #
  # The XML carries every value as text, so a JSON Schema declaring a number or a boolean would
  # otherwise receive a quoted string and fail the client's own validation. Values are coerced to the
  # type the schema asks for, and left as strings when the schema says nothing or the text does not
  # parse as that type -- a wrong-but-honest string beats a malformed number.
  def self.arguments_json(call : Call, definition : FunctionDef?) : String
    if json = call.json_args
      return json
    end
    types = {} of String => String
    if d = definition
      each_param(d) { |name, type, _desc, _req| types[name] = type }
    end
    JSON.build do |j|
      j.object do
        call.args.each do |k, v|
          j.field(k) { emit_typed(j, v, types[k]?) }
        end
      end
    end
  end

  private def self.emit_typed(j : JSON::Builder, raw : String, type : String?)
    text = raw.strip
    case type
    when "integer"
      if n = text.to_i64?
        j.number(n)
      else
        j.string(raw)
      end
    when "number"
      if f = text.to_f64?
        j.number(f)
      else
        j.string(raw)
      end
    when "boolean"
      case text.downcase
      when "true"  then j.bool(true)
      when "false" then j.bool(false)
      else              j.string(raw)
      end
    when "array", "object"
      # The model is asked for JSON directly for these; pass it through when it parses, and fall back
      # to a string so a malformed value is visible to the client rather than breaking the envelope.
      begin
        JSON.parse(text).to_json(j)
      rescue
        j.string(raw)
      end
    else
      j.string(raw)
    end
  end
end
