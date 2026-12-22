// include/strata/gemma4/engine.hpp - the Gemma 4 26B-A4B (GGUF architecture gemma4) engine path as a library:
// `strata` hands a gemma4 model to it at the top of main() (the family switch), and strata-gemma4 is a thin wrapper
// around the same entry point.  See src/gemma4/gemma4_engine.cu.
#pragma once

namespace strata::gemma4 {

/// The engine's command line (strata's own flag names where they mean the same thing: --native / --model,
/// --max-context, --tokens, --n, --force, --dump-full-logits, --serve; the family's own: --vision, --sfarbic).
/// --mtp / --spec are refused: "MTP not supported yet".  Returns the process exit code.
int run(int argc, char** argv);

}  // namespace strata::gemma4
