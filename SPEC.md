# SPEC.md — 技術仕様（OpenAI API 課金のみRAG）

## 1. アーキテクチャ
```
Client ──HTTP JSON──> FastAPI (/ask)
                         │
                 Retriever (cosine on NumPy)
                         │
             Embeddings (OpenAI text-embedding-3-small)
                         │
        Local storage (index.json with vectors & chunks)
                         │
                Generator (OpenAI gpt-4o-mini)
```
- ベクトルDB不使用。ローカル`index.json`にベクトルとメタデータを保存。

## 2. データフロー
1) 起動時: `docs/`を走査 → テキスト抽出（`pypdf`/UTF-8）  
2) 正規化 → チャンク化（既定: 600字 / overlap 100字）  
3) OpenAI埋め込み→ベクトルを`index.json`に格納  
4) `/ask`: 質問を埋め込み→全チャンクとコサイン類似→上位k件を連結→Chat APIへ  
5) 「要点→根拠」形式で返却

## 3. API
### POST /ask
Request:
```json
{"question": "文字列"}
```
Response:
```json
{"answer":"文字列","sources":["file1.md","file2.pdf"]}
```

## 4. 設定（環境変数）
- `OPENAI_API_KEY`（必須）
- `RAG_DOC_DIR`（既定: `./docs`）
- `RAG_INDEX_PATH`（既定: `./index.json`）
- `RAG_EMBED_MODEL`（既定: `text-embedding-3-small`）
- `RAG_CHAT_MODEL`（既定: `gpt-4o-mini`）
- `RAG_CHUNK_SIZE`（600）/`RAG_CHUNK_OVERLAP`（100）
- `RAG_TOP_K`（4）
- `RAG_MAX_CONTEXT_CHARS`（6000）
- `RAG_CORS_ALLOW_ORIGINS`（`*`）

## 5. セキュリティ
- 外部公開時はCORS/認証/ネットワーク制限を設定
- `docs/`に機微情報がある場合はアクセス権限を厳格化

## 6. 依存
- `fastapi`, `uvicorn`, `openai`, `numpy`, `pypdf`, `python-dotenv`

## 7. 拡張余地
- 差分埋め込み（ファイルハッシュ比較で未更新はスキップ）
- Top-k拡大＋BM25併用の再ランク
- SSEストリーミング応答
- Docker化／WPショートコード化
