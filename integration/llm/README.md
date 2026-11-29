# Local explanation model

The optional explanation service uses the official Apache-2.0
`Qwen/Qwen2.5-1.5B-Instruct-GGUF` Q4_K_M checkpoint at revision
`91cad51170dc346986eccefdc2dd33a9da36ead9`. Store its GGUF file privately
as `$HOME/threatlens-private/llm/model.gguf`; do not commit the weights. Its
verified EC2 SHA-256 is
`6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
The host port, `127.0.0.1:8014`, is not exposed through Caddy or the AWS
security group.

```sh
export LLM_MODEL_DIR_HOST="$HOME/threatlens-private/llm"
mkdir -p "$LLM_MODEL_DIR_HOST"
curl --fail --location --retry 3 \
  "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf?download=true" \
  --output "$LLM_MODEL_DIR_HOST/model.gguf.part"
mv "$LLM_MODEL_DIR_HOST/model.gguf.part" "$LLM_MODEL_DIR_HOST/model.gguf"
printf '%s  %s\n' \
  6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e \
  "$LLM_MODEL_DIR_HOST/model.gguf" | sha256sum -c -
sudo --preserve-env=LLM_MODEL_DIR_HOST docker compose -f integration/llm/compose.yaml up -d
curl -fsS http://127.0.0.1:8014/health
```

The host gateway opts in with
`THREATLENS_LLM_URL=http://127.0.0.1:8014/v1/chat/completions`. It sends only
checked finding categories and approved guidance to the local model. It never
sends uploaded bytes, message text, URL strings, repository names, paths, or
credential values. The model can write only a short overview; the recorded
scores, scanner findings, and deterministic finding descriptions remain the
source of truth. If the model is busy, times out, or returns invalid output,
the gateway returns its evidence-based description without failing analysis.

The container has a 2 GiB memory limit and 1.5 CPU limit to leave capacity for
the classifiers and scanner. It uses `restart: unless-stopped` for EC2 restarts.
This small CPU model may add noticeable response latency; run a live latency
check before relying on it in the demo.
