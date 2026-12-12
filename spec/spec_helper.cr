require "spec"
require "../src/shainet.cr"

# Several specs disable CUDA to build a CPU reference by setting the global
# SHAINET_DISABLE_CUDA flag. Some never restore it, and others restore it on a
# line that sits *after* their own `pending!` guard, so once the flag is set that
# guard aborts the example and the cleanup never runs. The flag is consulted on
# every availability query, so a single leak silently pends every GPU spec that
# happens to run later: the suite still reports success while quietly skipping
# GPU coverage, and which specs get skipped depends on file load order.
#
# Clearing it before each example makes that whole class of leak impossible.
# Specs that set it mid-example to compare against the CPU path are unaffected.
Spec.before_each { ENV.delete("SHAINET_DISABLE_CUDA") }

# Seeds the RNG behind Random.rand and Array#shuffle, which weight init and
# training draw from. On Crystal 1.22 that is a per-thread RNG, so the old
# Random::DEFAULT.new_seed is deprecated and no longer reaches the library.
# shortcut: Random.thread_default is :nodoc:; switch to an explicit rng if the library grows one.
def seed_global_rng(seed : UInt64, sequence : UInt64) : Nil
  Random.thread_default.new_seed(seed, sequence)
end

# Extract train data
