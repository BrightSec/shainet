# Qwen3.8 thinking controls, as its own chat template implements them.
#
# The template (tokenizer.chat_template in the GGUF) does two things:
#   - reasoning_effort puts one instruction line at the start of the system message: a sentence for
#     xhigh (the default) and for low, nothing for medium;
#   - enable_thinking=false ends the generation prompt with an empty "<think>\n\n</think>\n\n", so
#     the model answers directly.
# Recommended thinking-mode sampling, from the Qwen3.8-27B model card: temperature 1.0, top_p 0.95,
# top_k 20, min_p 0, presence_penalty 0, repetition_penalty 1.0.
#
# Qwen4 (GGUF qwen4exp) changes the template, and `QwenThinking.qwen4 = true` switches to it:
#   - the system message always opens with "Reasoning effort is set to {xhigh|high|low|off}." (high
#     is the default; there is no medium);
#   - the thought has no newlines around it: "<think>...</think>answer", and the generation prompt
#     is "<think>", or "<think></think>" with thinking off;
#   - tool results are their own "tool" turn rather than <tool_response> inside a user turn.
module QwenThinking
  class_property? qwen4 : Bool = false
  XHIGH = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key " \
          "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and " \
          "clarity in the final answer."
  LOW = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to " \
        "the conclusion without unnecessary elaboration."

  # The primer that disables thinking for one generation, appended after "<|im_start|>assistant\n".
  OFF_PRIMER = "<think>\n\n</think>\n\n"

  TEMPERATURE =  1.0
  TOP_P       = 0.95
  TOP_K       =   20

  # How one request should think. `instruction` is the Qwen3.8 system-message line (nil for none);
  # `level` the requested effort (xhigh, high, medium, low or none), which Qwen4 states itself.
  record Mode, enabled : Bool, instruction : String?, level : String = "xhigh"

  class EffortError < Exception
  end

  # Resolve an OpenAI reasoning effort (and an explicit enable_thinking) to the template's behaviour.
  # OpenAI's levels map onto Qwen's three: none disables thinking, minimal/low -> low, medium ->
  # medium, high/xhigh/absent -> xhigh (the template default).
  def self.mode(effort : String?, enable_thinking : Bool? = nil) : Mode
    return Mode.new(false, nil, "none") if enable_thinking == false
    case e = effort.try(&.downcase)
    when nil, "", "high", "xhigh" then Mode.new(true, XHIGH, e == "xhigh" ? "xhigh" : "high")
    when "medium"                 then Mode.new(true, nil, "medium")
    when "low", "minimal"         then Mode.new(true, LOW, "low")
    when "none"                   then Mode.new(false, nil, "none")
    else
      raise EffortError.new("Unsupported reasoning effort '#{effort}'. Supported: none, minimal, low, " \
                            "medium, high, xhigh.")
    end
  end

  # Qwen4's effort word for a mode: its template knows xhigh, high, low and off.
  def self.qwen4_effort(mode : Mode) : String
    return "off" unless mode.enabled
    case mode.level
    when "xhigh" then "xhigh"
    when "low"   then "low"
    else              "high"
    end
  end

  # A system message body with the effort line in front, as the template orders it.
  def self.with_instruction(body : String, mode : Mode) : String
    line = qwen4? ? "Reasoning effort is set to #{qwen4_effort(mode)}." : mode.instruction
    return body unless line
    body.empty? ? line : "#{line}\n\n#{body}"
  end

  # What follows "<|im_start|>assistant\n" in the generation prompt.
  def self.primer(mode : Mode) : String
    if qwen4?
      mode.enabled ? "<think>" : "<think></think>"
    else
      mode.enabled ? "<think>\n" : OFF_PRIMER
    end
  end

  # The primer that asks for an answer without reasoning.
  def self.off_primer : String
    qwen4? ? "<think></think>" : OFF_PRIMER
  end

  # A past assistant turn's body with its reasoning: {head, rest}. The head is tokenized on its own, as
  # the generation prompt encoded it, so a cached prompt stays a token prefix of the next one.
  def self.assistant_body(reasoning : String, body : String) : {String, String}
    if qwen4?
      {"<think>", "#{reasoning.strip}</think>#{body.strip}"}
    else
      {"<think>\n", "#{reasoning}\n</think>\n\n#{body}"}
    end
  end

  # A tool result as a chat turn: {role, content}.
  def self.tool_turn(content : String) : {String, String}
    qwen4? ? {"tool", "#{content}\n"} : {"user", "<tool_response>\n#{content}\n</tool_response>"}
  end
end
