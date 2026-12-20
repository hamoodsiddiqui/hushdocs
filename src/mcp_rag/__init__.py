"""HushDocs: privacy-focused local RAG.

Privacy defaults live here because Python runs this file before any
mcp_rag module, and huggingface_hub reads these variables only once, when
it is first imported. Setting them later has no effect.

- HF_HUB_OFFLINE=1: load models from the local cache only. Without it,
  every run contacts huggingface.co (a model-info request from
  transformers and a registry download for the User-Agent), even when the
  model is already downloaded. Measured: 0 connection attempts with it.
- HF_HUB_DISABLE_TELEMETRY=1: no usage pings.
- TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS="" (v0.3): Presidio's email and URL
  recognizers use tldextract, which by default downloads the public
  suffix list (raw.githubusercontent.com, publicsuffix.org) on first use.
  Measured: 10 connection attempts. With no URLs given it uses the copy
  bundled with the package: 0 attempts. No document text was ever sent,
  only a request for that public file, but any network call breaks the
  offline promise.
- HF_HUB_DISABLE_PROGRESS_BARS=1, only while offline: nothing is being
  downloaded, so the "Loading weights" bars are just noise around the
  results. With HF_HUB_OFFLINE=0 the download bars stay. Libraries that
  try to turn the bars back on would each print a warning; that one
  warning is ignored.

`setdefault` means a value you set yourself wins. To download the model
the first time, put HF_HUB_OFFLINE=0 in front of the command.
"""

import os
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
if os.environ["HF_HUB_OFFLINE"].strip().upper() in {"1", "TRUE", "YES", "ON"}:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore", message="Cannot enable progress bars", category=UserWarning)
os.environ.setdefault("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS", "")
