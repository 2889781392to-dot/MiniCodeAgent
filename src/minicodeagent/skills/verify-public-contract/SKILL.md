---
name: verify-public-contract
description: Diagnose a public API mismatch or a green local check that exercises a different caller, boundary, or revision from the requested behavior.
---

# Verify the public contract

Choose the check that distinguishes the most plausible competing implementations. Use the supplied task, starter declarations, visible callers and examples as sources.

Before reading the implementation, choose a pair of inputs that differ in one public condition. Write down what must change and what must stay the same. For example, contrast an absent field with an explicitly empty field, or permute equivalent input records. Assert only guarantees the caller can rely on. If order is unspecified, label an order-sensitive comparison as diagnostic. For a refactor, run the same pair on the untouched version and separate pre-existing mismatches from new ones.

- **Caller mismatch.** Write the smallest consumer of the supplied interface. Use its declared types, access syntax and companion files. When a declaration is missing, distinguish a dependency supplied by a caller from a deliverable. Keep speculative stand-ins in an isolated check, outside the delivered source. Observe the actual return value, output bytes or state through the consumer.
- **State or algorithm boundary.** Use a worked example, a small hand-derived result or an independent invariant. Probe both sides of the transition in question. A round trip can pass when its two halves share the same mistake. For mutable objects, observe the state after a second operation.
- **Ground expected results.** For each consequential assertion, identify what the public material says about that entry point and input domain. Use a stated example, or work out the expected value from a stated rule independently of your code. If the value depends on an extra assumption, name it and test what holds without it. If the contract leaves a return value or error signal unspecified, leave that choice open. A passing self-test shows what your code did. It cannot establish what the task required.
- **Compatibility.** For a behavior-preserving edit, capture an example on the unmodified code first. Compare the same input and exact output after editing. For a new behavior, vary one property the public rule distinguishes. Derive the expectation before running your implementation.
- **Repair and recheck.** Keep the first reproducible public failure. After editing production code, rerun the original check on the final revision. If the check itself was wrong, record why its expectation changed and report the new result separately. A successful build or an empty test run establishes no behavioral result.
