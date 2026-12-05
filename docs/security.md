# Evidence-led security work

Every compatible chat model receives the selected core instructions. Native tool-capable models can use the existing bounded agent loop: objective and constraints, evidence, next action, observation, verification, then completion or a checkpoint. Tools and permissions remain application-controlled. The UI displays actual native thinking where exposed and reports available effort choices; no private thought transcript is fabricated for other models.

```sh
fih security 'Review this project for unsafe path handling; run its existing tests' --workspace /path/to/project --access workspace
fih models guide
fih models inspect forge-gemma4-12b:latest
fih prompts inspect CYBERSECURITY_REVIEW
```

The new editable `CYBERSECURITY_REVIEW` asset covers defensive code/configuration review, incident triage, hardening, evidence, severity, mitigations and safe verification. It is versioned separately from the user's original nine assets. It adds no tools or grants. It is **experimental and opt-in**:

```sh
fih security 'Review the selected local fixture' --security-module --workspace /path/to/lab --access workspace
# In a terminal session:
/prompts use CORE_SHORT security-review
```

Default `fih security` retains the configured core and normal bounded tools/retrieval without automatically adding this module. The agent router retains Gemma as the default for substantial tool tasks, with live capability/memory checks and user override.

## Evaluation

Three held-out security classification tasks covered parameter binding, TLS verification and a path-prefix boundary. Three prompt variants were tested on three exact local artifacts,27 observations total, with matched 4K context, 128 output tokens, native thinking off, temperature 0.25 and seed 42. One observation per case/variant is insufficient for reliable percentile or general domain claims.

| Model | Native baseline | Core | Core + security module |
|---|---:|---:|---:|
| Qwen3.5 4B | 2/3 | 2/3 | 2/3 |
| Candid reasoning 4B | 2/3 | 1/3 | 1/3 |
| Gemma4 12B | 2/3 | 3/3 | 3/3 |

Counts require the correct requested classification. Format failures and truncated answers remain in the raw records. The candid model incorrectly classified TLS verification under core/module prompts and exhausted its short output reserve on path analysis. The added module improved none of the core-only scores, so it was not promoted as a default.

These results do not establish frontier-level cybersecurity ability, universal correctness, or an intelligence upgrade. Inspect sources and execute independent checks. The workflow is for defensive and authorized work; general host access is not permission for intrusion into other systems. No malware request from private session history was replayed or executed during verification.
