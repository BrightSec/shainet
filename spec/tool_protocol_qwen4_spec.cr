require "spec"
require "../examples/tool_protocol"

describe "ToolProtocol.render_tools_qwen4" do
  # The tool block of llama.cpp's rendering (/apply-template, Qwen4-35B-A3B's own chat template) for
  # this declaration, byte for byte.
  it "matches the Qwen4 chat template" do
    params = JSON.parse(%({"type":"object","properties":{"city":{"type":"string","description":"City name"}},"required":["city"]}))
    tools = [ToolProtocol::FunctionDef.new("get_weather", "Current weather for a city", params)]
    ToolProtocol.render_tools_qwen4(tools).should eq(
      "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with " \
      "function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": " \
      "{\"name\": \"get_weather\", \"description\": \"Current weather for a city\", \"parameters\": {\"type\": " \
      "\"object\", \"properties\": {\"city\": {\"type\": \"string\", \"description\": \"City name\"}}, " \
      "\"required\": [\"city\"]}}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n" \
      "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n" \
      "</function>\n</tool_call>")
  end
end
