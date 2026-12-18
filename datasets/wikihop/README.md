# WikiHop

Use a locally obtained [QAngaroo WikiHop](https://qangaroo.cs.ucl.ac.uk/) split. The [example](example.json) contains two fictional records for testing the loader. It contains no benchmark questions.

The [loader](loader.py) accepts a JSON list, a JSON object with a `data` list, a single record or a JSONL file with one record per line. Each record uses the following fields.

| Field | Expected content |
| --- | --- |
| `id` | Optional question ID |
| `query` | Nonempty text |
| `candidates` | Ordered list of distinct candidate strings |
| `supports` | Ordered list of text passages |
| `answer` | One exact candidate string, required for accuracy |

For the [example command](../../docs/models.md#evaluate-local-checkpoints), put the split at `datasets/wikihop/dev.json` or pass its actual path. Supply a local tokenizer with a CLS or BOS token and a SEP or EOS token. The adapter concatenates the question, all candidates and as much support text as fits. The answer label stays separate. A linear head scores the separator preceding each candidate. Training must use the same encoding, order and scoring convention.

Each input is unpadded. The length limit preserves the question and candidates and truncates the supporting text. The loader raises an error if that leaves insufficient space. A fixed-length preset may therefore be incompatible with a real example. Generate layouts automatically for variable lengths.

Real splits belong outside version control. With an editable installation, the package name is `hipc_wikihop`.
