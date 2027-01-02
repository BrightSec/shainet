module SHAInet
  class SimpleMatrix
    property rows : Int32
    property cols : Int32
    getter data : Array(Float32)

    def initialize(@rows : Int32, @cols : Int32, init : Float32 = 0.0_f32)
      @data = Array(Float32).new(@rows * @cols, init)
    end

    def initialize(@rows : Int32, @cols : Int32, init : Float64)
      @data = Array(Float32).new(@rows * @cols, init.to_f32)
    end

    def self.zeros(rows : Int32, cols : Int32)
      new(rows, cols, 0.0)
    end

    def self.ones(rows : Int32, cols : Int32)
      new(rows, cols, 1.0)
    end

    def self.tensor(rows : Int32, cols : Int32)
      TensorMatrix.new(rows, cols)
    end

    def [](r : Int32, c : Int32) : Float64
      @data[r * @cols + c].to_f64
    end

    def []=(r : Int32, c : Int32, v : Float32)
      @data[r * @cols + c] = v
    end

    def []=(r : Int32, c : Int32, v : Float64)
      @data[r * @cols + c] = v.to_f32
    end

    def +(other : SimpleMatrix)
      raise ArgumentError.new("size mismatch") unless @rows == other.rows && @cols == other.cols
      result = SimpleMatrix.new(@rows, @cols)
      @rows.times do |i|
        @cols.times do |j|
          result[i, j] = self[i, j] + other[i, j]
        end
      end
      result
    end

    def -(other : SimpleMatrix)
      raise ArgumentError.new("size mismatch") unless @rows == other.rows && @cols == other.cols
      result = SimpleMatrix.new(@rows, @cols)
      @rows.times do |i|
        @cols.times do |j|
          result[i, j] = self[i, j] - other[i, j]
        end
      end
      result
    end

    def *(other : SimpleMatrix)
      raise ArgumentError.new("size mismatch") unless @cols == other.rows
      matmul_into!(other, SimpleMatrix.new(@rows, other.cols))
    end

    # dest = self * other, row-major (i-k-j) over raw pointers with a Float64 row
    # accumulator. Each output still sums k in ascending order in Float64 and is
    # rounded to Float32 once, exactly like the old i-j-k loop, so the bits match;
    # only the loop order changes, which makes the inner loop contiguous.
    # The one difference: when a result is NaN, its sign bit may differ (the
    # vectorised adds may keep the other operand's NaN). `dest` must not be `other`.
    def matmul_into!(other : SimpleMatrix, dest : SimpleMatrix) : SimpleMatrix
      raise ArgumentError.new("size mismatch") unless @cols == other.rows && dest.rows == @rows && dest.cols == other.cols
      check_storage!
      other.check_storage!
      dest.check_storage!
      n = other.cols
      kk = @cols
      a = @data.to_unsafe
      b = other.data.to_unsafe
      c = dest.data.to_unsafe
      # Rows are independent, so the pool may split them.
      CPUKernels.parallel(@rows, n.to_i64 * kk) do |first, last|
        accp = Pointer(Float64).malloc(n)
        (first...last).each do |i|
          n.times { |j| accp[j] = 0.0 }
          arow = a + i * kk
          kk.times do |k|
            aik = arow[k].to_f64
            brow = b + k * n
            n.times { |j| accp[j] += aik * brow[j].to_f64 }
          end
          crow = c + i * n
          n.times { |j| crow[j] = accp[j].to_f32 }
        end
      end
      dest
    end

    # self += a^T * b without materialising a^T (a: r x m, b: r x n, self: m x n).
    # Same rounding as the old `self + a.transpose * b`: the product sum is rounded
    # to Float32, then added in Float64 and rounded again.
    # Converts with the unchecked `to_f32!` so the store loop vectorises: same bits
    # for every in-range value, but an out-of-range sum becomes ±Inf instead of
    # raising OverflowError. Training checks for that once per batch.
    def add_at_b!(a : SimpleMatrix, b : SimpleMatrix) : SimpleMatrix
      raise ArgumentError.new("size mismatch") unless a.rows == b.rows && @rows == a.cols && @cols == b.cols
      check_storage!
      a.check_storage!
      b.check_storage!
      m = a.cols
      n = b.cols
      ap = a.data.to_unsafe
      bp = b.data.to_unsafe
      c = @data.to_unsafe
      acc = Slice(Float64).new(n, 0.0)
      accp = acc.to_unsafe
      m.times do |i|
        n.times { |j| accp[j] = 0.0 }
        a.rows.times do |r|
          ari = ap[r * m + i].to_f64
          brow = bp + r * n
          n.times { |j| accp[j] += ari * brow[j].to_f64 }
        end
        crow = c + i * n
        n.times { |j| crow[j] = (crow[j].to_f64 + accp[j].to_f32!.to_f64).to_f32! }
      end
      self
    end

    # dest = self * w^T without materialising w^T (self: r x n, w: m x n, dest: r x m).
    # Sums in the same order as `self * w.transpose`. Unchecked `to_f32!` like `add_at_b!`.
    def mul_bt_into!(w : SimpleMatrix, dest : SimpleMatrix) : SimpleMatrix
      raise ArgumentError.new("size mismatch") unless @cols == w.cols && dest.rows == @rows && dest.cols == w.rows
      check_storage!
      w.check_storage!
      dest.check_storage!
      n = @cols
      a = @data.to_unsafe
      wp = w.data.to_unsafe
      c = dest.data.to_unsafe
      @rows.times do |r|
        arow = a + r * n
        w.rows.times do |i|
          wrow = wp + i * n
          sum = 0.0
          n.times { |j| sum += arow[j].to_f64 * wrow[j].to_f64 }
          c[r * w.rows + i] = sum.to_f32!
        end
      end
      dest
    end

    # The raw-pointer kernels trust rows * cols; `rows` and `cols` are settable, so check.
    protected def check_storage!
      raise ArgumentError.new("matrix storage smaller than rows * cols") if @data.size < @rows * @cols
    end

    def *(scalar : Number)
      result = SimpleMatrix.new(@rows, @cols)
      @rows.times do |i|
        @cols.times do |j|
          result[i, j] = self[i, j] * scalar.to_f64
        end
      end
      result
    end

    def transpose
      result = SimpleMatrix.new(@cols, @rows)
      @rows.times do |i|
        @cols.times do |j|
          result[j, i] = self[i, j]
        end
      end
      result
    end

    # Transpose the matrix into an existing destination matrix in-place.
    # This avoids allocating a new matrix on each call.
    def transpose_into!(dest : SimpleMatrix)
      raise ArgumentError.new("size mismatch") unless dest.rows == @cols && dest.cols == @rows
      check_storage!
      dest.check_storage!
      src = @data.to_unsafe
      d = dest.data.to_unsafe
      @rows.times do |i|
        row = src + i * @cols
        @cols.times { |j| d[j * @rows + i] = row[j] }
      end
      dest
    end

    def to_a
      Array.new(@rows) do |i|
        Array.new(@cols) do |j|
          self[i, j].to_f64
        end
      end
    end

    # Construct a matrix from a nested Array
    def self.from_a(array : Array(Array(GenNum)))
      rows = array.size
      cols = array.first.size
      m = SimpleMatrix.new(rows, cols)
      rows.times do |i|
        cols.times do |j|
          m[i, j] = array[i][j].to_f32
        end
      end
      m
    end

    # Fill the matrix with random values in the given range. `rng` nil draws from
    # the thread's default generator, as `rand` does.
    def random_fill!(min : Float64 = -0.1, max : Float64 = 0.1, rng : Random? = nil)
      r = rng || Random.thread_default
      @rows.times do |i|
        @cols.times do |j|
          self[i, j] = r.rand(min..max)
        end
      end
      self
    end

    # Slice a range of columns into the provided destination matrix.
    def slice_cols_into!(dest : SimpleMatrix, start_col : Int32, length : Int32)
      raise ArgumentError.new("size mismatch") unless dest.rows == @rows && dest.cols == length
      @rows.times do |i|
        length.times do |j|
          dest[i, j] = self[i, start_col + j]
        end
      end
      dest
    end

    # Slice a range of columns from the matrix
    def slice_cols(start_col : Int32, length : Int32)
      result = SimpleMatrix.new(@rows, length)
      slice_cols_into!(result, start_col, length)
      result
    end

    # Set a range of columns in-place from another matrix
    def set_cols!(start_col : Int32, other : SimpleMatrix)
      raise ArgumentError.new("row mismatch") unless other.rows == @rows
      other.cols.times do |j|
        @rows.times do |i|
          self[i, start_col + j] = other[i, j]
        end
      end
    end

    # Return a sub-matrix containing rows [start_row, start_row + length)
    def slice_rows(start_row : Int32, length : Int32) : SimpleMatrix
      result = SimpleMatrix.new(length, @cols)
      length.times do |i|
        @cols.times do |j|
          result[i, j] = self[start_row + i, j]
        end
      end
      result
    end

    def clone
      check_storage!
      dup = SimpleMatrix.new(@rows, @cols)
      dup.data.to_unsafe.copy_from(@data.to_unsafe, @rows * @cols)
      dup
    end

    # In-place element-wise addition.
    def add!(other : SimpleMatrix)
      raise ArgumentError.new("size mismatch") unless other.rows == @rows && other.cols == @cols
      @rows.times do |i|
        @cols.times do |j|
          self[i, j] += other[i, j]
        end
      end
      self
    end

    # Add a bias row vector to each row of the matrix in-place.
    def add_bias!(bias : SimpleMatrix)
      raise ArgumentError.new("bias size mismatch") unless bias.rows == 1 && bias.cols == @cols
      check_storage!
      bias.check_storage!
      d = @data.to_unsafe
      bp = bias.data.to_unsafe
      @rows.times do |i|
        row = d + i * @cols
        @cols.times { |j| row[j] = (row[j].to_f64 + bp[j].to_f64).to_f32 }
      end
      self
    end

    # Element-wise ReLU activation in-place.
    def relu!
      @rows.times do |i|
        @cols.times do |j|
          v = self[i, j]
          self[i, j] = v > 0 ? v : 0.0
        end
      end
      self
    end

    # Apply dropout in-place using the given probability in the range 0.0..1.0.
    def dropout!(prob : Float64)
      raise ArgumentError.new("prob must be between 0 and 1") unless 0.0 <= prob && prob <= 1.0
      return self if prob <= 0.0
      if prob >= 1.0
        @rows.times { |i| @cols.times { |j| self[i, j] = 0.0 } }
        return self
      end

      scale = 1.0 / (1.0 - prob)
      @rows.times do |i|
        @cols.times do |j|
          self[i, j] = Random.rand < prob ? 0.0 : self[i, j] * scale
        end
      end

      self
    end

    # Multiply each column by the corresponding value in a row vector in-place.
    def mul_row_vector!(vec : SimpleMatrix)
      raise ArgumentError.new("vector size mismatch") unless vec.rows == 1 && vec.cols == @cols
      @rows.times do |i|
        @cols.times do |j|
          self[i, j] *= vec[0, j]
        end
      end
      self
    end

    # Convert SimpleMatrix to CudaMatrix for GPU operations
    def to_cuda : CudaMatrix
      result = CudaMatrix.new(@rows, @cols)
      # Use batch copy through raw data for better performance
      @rows.times do |i|
        @cols.times do |j|
          result.unsafe_set(i, j, self[i, j])
        end
      end
      result.sync_to_device!("simple_to_cuda_conversion")
      result
    end

    # Apply softmax to each row in-place.
    def softmax_rows!
      @rows.times do |i|
        row_max = -Float64::INFINITY
        @cols.times { |j| row_max = Math.max(row_max, self[i, j]) }

        row_sum = 0.0
        @cols.times do |j|
          val = Math.exp(self[i, j] - row_max)
          self[i, j] = val
          row_sum += val
        end

        @cols.times do |j|
          self[i, j] = self[i, j] / row_sum
        end
      end
      self
    end
  end
end
