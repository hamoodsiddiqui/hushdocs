#!/usr/bin/env bash
# End-to-end demo on the invented documents in eval/corpus (no private data).
#   bash scripts/demo.sh            # search + masking (needs the search models)
#   ASK=1 bash scripts/demo.sh      # also a local LLM answer (needs ~8 GB model + GPU)
# First time: HF_HUB_OFFLINE=0 bash scripts/demo.sh   (downloads models once)
set -euo pipefail
cd "$(dirname "$0")/.."
work=$(mktemp -d -t mcp-rag-demo-XXXX)
trap 'rm -rf "$work"' EXIT
touch "$work/no-rules.toml"   # demo uses default masking only, not your own rules file
export PYTHONWARNINGS=ignore

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "1. Build demo PDFs from eval/corpus (handbooks, contracts, a CV, price lists, a chart report)"
python -c "from mcp_rag.evaluation.corpus import build_corpus; print(*[p.name for p in build_corpus('eval/corpus', '$work/pdfs')], sep='  ')"

step "2. Index them: read, chunk, embed (dense + BM25), store in a local Qdrant folder"
mcp-rag index "$work/pdfs" --store "$work/index" 2>/dev/null

step "3. Search (local terminal: real text)"
mcp-rag search "How many vacation days do full-time staff at Northwind get each year?" -k 2 --store "$work/index" 2>/dev/null

step "4. The same kind of search as an agent would receive it: masked"
mcp-rag search "Where does Jane work and how can I contact her?" -k 1 --masked --full \
    --store "$work/index" --config "$work/no-rules.toml" 2>/dev/null

step "5. Masking preview on any text (nothing is sent anywhere)"
mcp-rag mask "Call Maria Lopez on +44 20 7946 0958 or write to maria.lopez@example.org." \
    --config "$work/no-rules.toml" 2>/dev/null

if [[ "${ASK:-0}" == "1" ]]; then
    step "6. A local LLM answers with citations, or says it doesn't know"
    mcp-rag ask "What is Northwind's hotel limit per night in Tokyo?" --store "$work/index" 2>/dev/null
    mcp-rag ask "What is the CEO's salary at Northwind?" --store "$work/index" 2>/dev/null
fi

step "Done. To use it from a coding agent, see docs/mcp-setup.md"
