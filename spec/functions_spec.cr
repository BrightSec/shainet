require "./spec_helper"

describe SHAInet do
  it "keeps extreme finite activations and normalized logits finite" do
    SHAInet.softmax([1000.0, 1001.0]).each(&.finite?.should(be_true))
    SHAInet.softmax([1000.0, 1001.0]).sum.should be_close(1.0, 1e-12)
    SHAInet.log_softmax([1000.0, 1001.0]).sum { |x| Math.exp(x) }.should be_close(1.0, 1e-12)
    SHAInet._tanh(1000).should be_close(1.0, 1e-12)
    SHAInet._bp_sigmoid(-1000).should be_close(-1.0, 1e-12)
    SHAInet._log_sigmoid(1000).should be_close(1.0, 1e-12)
    SHAInet._log_sigmoid_prime(1000).finite?.should be_true
  end

  it "normalizes extreme matrix rows without changing the input" do
    rows = [[1000.0, 1001.0], [-1000.0, -1001.0]]
    matrix = SHAInet::SimpleMatrix.from_a(rows)
    actual = SHAInet.softmax_rows(matrix)
    rows.each_with_index do |row, i|
      SHAInet.softmax(row).each_with_index { |expected, j| actual[i, j].should be_close(expected, 1e-6) }
    end
    matrix.to_a.should eq(rows)
  end

  puts "############################################################"
  it "check sigmoid" do
    puts "\n"
    ((0..1).includes?(SHAInet.sigmoid.call(0.5).first)).should be_true
  end

  puts "############################################################"
  it "check bp_sigmoid" do
    puts "\n"
    ((-1..1).includes?(SHAInet.bp_sigmoid.call(0.5).first)).should be_true
  end

  puts "############################################################"
  it "check log_sigmoid" do
    puts "\n"
    ((0..1).includes?(SHAInet.log_sigmoid.call(0.5).first)).should be_true
  end

  puts "############################################################"
  it "check tanh" do
    puts "\n"
    ((-1..1).includes?(SHAInet.tanh.call(0.5).first)).should be_true
  end

  puts "############################################################"
  it "check relu" do
    puts "\n"
    ((0..Int64::MAX).includes?(SHAInet.relu.call(0.5).first)).should be_true
  end

  puts "############################################################"
  it "check l_relu" do
    puts "\n"
    ((Int64::MIN..Int64::MAX).includes?(SHAInet.l_relu.call(0.5).first)).should be_true
  end

  puts "############################################################"
  # it "check cross entropy" do
  puts "\n"

  #   puts SHAInet.cross_entropy_cost(0.0, 1.0)
  # end

  puts "############################################################"
  it "check softmax" do
    puts "\n"
    array = [1, 2, 3, 4]
    sf_array = SHAInet.softmax(array)
    puts sf_array
    puts "Array sum: #{sf_array.sum}"
  end

  puts "############################################################"
  it "check log_softmax" do
    puts "\n"
    array = [1, 2, 3, 4]
    sf_array = SHAInet.log_softmax(array)
    puts sf_array
    puts "Array sum: #{sf_array.sum}"
  end
end
