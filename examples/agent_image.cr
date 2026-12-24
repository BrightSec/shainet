module AgentDemo
  module ImageInput
    extend self

    def projector(model : String) : String?
      if path = ENV["SHAINET_MMPROJ"]?
        return File.expand_path(path, home: true)
      end
      dir = File.dirname(File.expand_path(model))
      [dir, File.dirname(dir)].each do |root|
        %w[mmproj-F16.gguf mmproj-BF16.gguf mmproj-F32.gguf mmproj.gguf].each do |name|
          path = File.join(root, name)
          return path if File.file?(path)
        end
      end
      nil
    end

    def command(input : String) : {String, String}
      match = input.match(/\A\/image\s+(?:"([^"]+)"|'([^']+)'|([^\s'"]+))(?:\s+(.+))?\z/m)
      raise ArgumentError.new("usage: /image \"path to image\" [question]") unless match
      {match[1]? || match[2]? || match[3], match[4]? || "Describe this image."}
    end

    def resize(width : Int32, height : Int32) : {Int32, Int32}
      tile = SHAInet::Qwen4Vision::TILE
      max = SHAInet::Qwen4Vision::MAX_TOKENS
      raise "invalid image dimensions" unless width > 0 && height > 0
      w, h = width / tile, height / tile
      if w.round * h.round > max
        factor = Math.sqrt(max / (w * h))
        w, h = (w * factor).floor, (h * factor).floor
      elsif w.round * h.round < 8
        factor = Math.sqrt(8 / (w * h))
        w, h = (w * factor).ceil, (h * factor).ceil
      end
      cols, rows = w.round.to_i.clamp(1, max), h.round.to_i.clamp(1, max)
      {cols * tile, rows * tile}
    end

    # Pass only the bytes, never a model-supplied filename or ImageMagick pseudo-URL.
    private def magick(data : Bytes, format : String, args : Array(String)) : Bytes
      output = IO::Memory.new
      limits = %w[-limit width 16384 -limit height 16384 -limit memory 256MiB -limit map 512MiB -limit disk 0]
      status = Process.run("magick", limits + ["#{format}:-[0]", "-auto-orient"] + args,
        input: IO::Memory.new(data), output: output)
      raise "cannot decode image (invalid or too large)" unless status.success?
      output.to_slice
    rescue File::NotFoundError
      raise "image input requires ImageMagick 7 (magick)"
    end

    def read(path : String, projector : String) : SHAInet::Qwen4Image
      raise "missing vision projector: #{projector}" unless File.file?(projector)
      raise "not a file: #{path}" unless File.file?(path)
      raise "image exceeds 32 MiB" if File.size(path) > 32 * 1024 * 1024
      data = File.read(path).to_slice
      format = if data.size >= 8 && data[0, 8] == "\x89PNG\r\n\x1a\n".to_slice
                 "png"
               elsif data.size >= 3 && data[0, 3] == "\xff\xd8\xff".to_slice
                 "jpeg"
               elsif data.size >= 12 && data[0, 4] == "RIFF".to_slice && data[8, 4] == "WEBP".to_slice
                 "webp"
               else
                 raise "unsupported image: expected PNG, JPEG or WebP"
               end
      dims = String.new(magick(data, format, ["-format", "%w %h", "info:"])).split
      width, height = resize(dims[0].to_i, dims[1].to_i)
      rgb = magick(data, format, ["-background", "white", "-alpha", "remove", "-colorspace", "sRGB",
                                  "-filter", "Catrom", "-resize", "#{width}x#{height}!", "-depth", "8", "rgb:-"])
      SHAInet::Qwen4Vision.encode(projector, rgb, width, height)
    end
  end

  def self.image_tool : Tool
    Tool.new("view_image", "Inspect a local PNG, JPEG or WebP image, including screenshots. Returns its visual content.",
      [ToolParam.new("path", "string", "Image path, relative to the workspace or absolute.")]) do |_|
      "Error: view_image is run by the agent loop"
    end
  end
end
