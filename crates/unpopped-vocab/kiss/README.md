# Vendored KISS artifacts

Files here are **copied verbatim** from the KISS repository. They are not edited,
reformatted, or trimmed — a vendored copy that has been touched cannot be
compared against its source with `diff`, which is the only thing that makes
vendoring better than retyping.

| File | Source path in KISS | Vendored from commit |
|---|---|---|
| `dtype_manifest.json` | `conformance/corpus/dtype_manifest.json` | `e786097` (blob `129690fe20618e3c2b702c008e1e730369d72de9`) |
| `structure_key_vectors.json` | `conformance/corpus/structure_key_vectors.json` | `bafbe07` (blob `05c7a99bff4451dad318393c3360ac254d598da1`) |
| `structure_key_derivation_vectors.json` | `conformance/corpus/structure_key_derivation_vectors.json` | `bafbe07` (blob `313a03f0e0805f382e63801b943f34a0b2bf2529`) |

`bafbe07` is KISS `main` as read on 2026-10-28 (KISS#713). It is a single commit
for all three files, so the table cannot name two different spec states.

### Re-vendored 2026-12-24 from KISS `7ab8247` (0.38.1, `sk8`): dtype `s1z4m11` (KISS-CLASSIFY-6.1-0024)

`dtype_manifest.json` gains the row `s1z4m11` (int, 16 bits, usable) and `structure_key_vectors.json` gains it in the recognition and usable sets and two positive vectors; `structure_key_derivation_vectors.json` is unchanged (blob `c11f2bbbabd3f5928460b8bcec7a6be371d1a4ab` at both). All three are copied verbatim with `git show 7ab8247:conformance/corpus/<file>`; each `git hash-object` equals the KISS blob.

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `79ecba898619c3e1fc3b72a86bfab559aac39d1d` | `5851724eb1dd7f194ed76794a4ac3ce4fb3acd0630e8f4f62e1d8757c5010a32` | 5113 |
| `structure_key_vectors.json` | `b46ef24a65e16773b96f17d31be10823a4aee513` | `1f33029ff2410b76aba5c24694f4b4f11021146aff058b2043e8cfd4c8e5be54` | 44186 |
| `structure_key_derivation_vectors.json` | `c11f2bbbabd3f5928460b8bcec7a6be371d1a4ab` | `e8d5065dd35f3ac0da413fe7cb40e61b0ec0100bb600ecce86b9830b466118f4` | 79694 |

### Re-vendored 2026-12-12 from KISS `870eb2b2` (0.36.0 proposed, `sk8`): dtypes `i2` and `u2` (KISS-CLASSIFY-6.1-0023)

`dtype_manifest.json` gains the rows `i2` (int, 2 bits) and `u2` (uint, 2 bits), and `structure_key_vectors.json` gains them in the recognition and usable sets (`recognition_count` 36 to 38, `usable_count` 32 to 34). Verified after writing: each `git hash-object` equals the KISS blob at `870eb2b2`, 0 CR bytes. `structure_key_derivation_vectors.json` is unchanged (blob `c11f2bbbabd3f5928460b8bcec7a6be371d1a4ab` at both).

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `e13700c3919ae5fc9488ab368965ddb90550878d` | `48f09e42f1203416a3c510be487cf76ee8e3aadd42753356cda17b17ad0ba64c` | 4988 |
| `structure_key_vectors.json` | `058c65f59728658b3f824477268df0206ee76f40` | `48a584fc0322890a7bb7575ccf00b30c75a9a67013232ad55bc5ecac1d891733` | 43422 |

### Re-vendored 2026-12-12 from KISS `6eb6cc6` (0.35.0 proposed, `sk8`): dtype `f8ue5m3` (KISS-CLASSIFY-6.1-0022)

`dtype_manifest.json` gains the row `f8ue5m3` (float, 8 bits, usable) and `structure_key_vectors.json` gains it in the recognition and usable sets (`recognition_count` 35 to 36, `usable_count` 31 to 32). Verified after writing: each `git hash-object` equals the KISS blob at `6eb6cc6`, 0 CR bytes. `structure_key_derivation_vectors.json` is unchanged (blob `c11f2bbbabd3f5928460b8bcec7a6be371d1a4ab` at both). The format's sources, as KISS records them: NVIDIA/cutlass `float8.h` `float_ue5m3_t` at `4c307811`; the bias has that one source.

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `2d31ca73e2bfcc0e668274d647f4872a3ca69824` | `1baab1e35a3d5a656553c8d1f89c929041ed6f969c809f614b42b24e17015c6d` | 4759 |
| `structure_key_vectors.json` | `95ff0d5d77d8bb6fead3b0f5af2103f68cf6b07a` | `a770c0d566804ccbe4ab5fba41e8c3941c420b5035849f16d01d357e9750ca9e` | 43297 |

### Re-vendored 2026-12-09 from KISS `cc436a2` (0.25.0, `sk8`): reserved dtype `f8e4m3b15` (KISS-CLASSIFY-6.1-0021)

`dtype_manifest.json` gains the row `f8e4m3b15` (float, 8 bits, reserved) and `structure_key_vectors.json` gains it in the recognition set and the reserved list (`recognition_count` 34 to 35). Verified after writing: each `git hash-object` equals the KISS blob at `cc436a2`, 0 CR bytes. `structure_key_derivation_vectors.json` is unchanged (blob `c11f2bbbabd3f5928460b8bcec7a6be371d1a4ab` at both).

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `f9d32367118854783fc0cc10a8a8e567e8b6fb8d` | `93476443ce8eaefc6c1b97e4e3fd651a574cf1a58567b5fc8ce12aac8f10a4c9` | 4633 |
| `structure_key_vectors.json` | `62c441f3cceb8df50f3728a77ffc70132ce6957b` | `33fdbd41c40c0aa6f5fe1bf7fad3b1dd489730f785fc2c12a61048a186aa72c1` | 43267 |

### Re-vendored 2026-11-14 from KISS `11407f7` (0.18.0, `sk8`, unpopped-vocab 0.47.0)

KISS boards 430, 443 and 444 (PR KISS#822, `docs/plan-sk8-batch.md`): `sk7` to `sk8`. Every operand sub-key ends in its operand's dtype (`co/00/v4/d16/f` becomes `co/00/v4/d16/f/f32`, `dl`/`dc` after it) and the first sub-key's dtype is the cell's primary dtype; a quantized contraction's field ends `/q<sdt>/g16` or `/g32` (the product of the weight's `block_shape`, axis implied); `x<n>` is gone; Vulkan vocabulary 6. The three vendored files changed (every prefix and sub-key, nine new decline vectors in the key corpus, four new derivation vectors, three new typed decline names). Verified after writing: each `git hash-object` equals the KISS blob at `11407f7`, 0 CR bytes.

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `195db1a26fb7c557ed8defbaa084be8e5ba670db` | `fadbd56a55ae69de4a53d77df6ae8985083aa107261429ce97919bc3d19eca3a` | 3650 |
| `structure_key_vectors.json` | `8422a0420c3d929beaacbdc1f4219da3c544d624` | `b0347293cfe4c4be8c1e52cb8ccc4b884b85151a5a50d5dd34f9ed1482aff578` | 42772 |
| `structure_key_derivation_vectors.json` | `e28bb6b29ed809580e46132a331754ee2aa2e498` | `c146b450398d36992b6c21727f8c911723bf139d91d3d0336b018ce3b86b9868` | 66612 |

What it required here: `STRUCTURE_KEY_VERSION` 8; `OperandKey::dtype`; `ContractionKey::block` with `BlockLength` (`g16`, `g32`) and `OperandDesc::with_block_shape`; `TokenDecline::{PrimaryDtypeMismatch, OperandDtypeDisagrees, BadBlockLength}` and `DeriveDecline::{BlockLengthUnsupported, BlockLengthMissing, ReservedOperandDtype}` (a reserved dtype at any operand now declines); the reserved-dtype atom scan also splits on `;`; the strict decode refuses what `parse_token` attributes. Vectors: 36 positive and 38 decline in the byte-match leg, 75 derivation vectors all matching (the KNOWN RESIDUAL of `tests/scale_sibling_model.rs`, an e8m0 and an f16 scale keying alike, is closed by the per-operand dtype). Not vendored: `opattrs_vectors.json`, `opattrs_value_vectors.json`, `announce_vectors.json` and the matmul blob: nothing here reads or writes an op-attributes blob (`git grep -i opattrs` finds only a doc comment). The three files above supersede the rows below.

### Re-vendored 2026-11-14 from KISS `cc67e48` (0.17.1, `sk7`, unpopped-vocab 0.46.0)

KISS#811 (padding_lo/hi), #812 (matmul accumulator/math_fidelity/precision_tag, packed reductions) and #813 (Contract 6.5-0009 pins) changed no key byte but the schema event itself: `sk6` to `sk7`, `MAX_OPERANDS` 8 to 16 (Classify 6.4-0002; KISS `docs/sk7-vector-changes.md`). Every token prefix moved `sk6|` to `sk7|`; four vectors were added (`operand_count_9_above_the_sk6_limit`, `operand_count_16_at_max_operands`, `operand_count_17_over_max_operands`, `retired_sk6_token`). `dtype_manifest.json` changed two members (`structure_key_schema_version` 7, `token_prefix` `sk7`). Verified after writing: each `git hash-object` equals the KISS blob at `cc67e48`, 0 CR bytes.

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `5bd3a9a4970395d4acd3b44cdc135be73bc5d23c` | `e2b6e02ce1634bea98bc988d5035f45638f4300fffae7ec378c665671efc2497` | 3650 |
| `structure_key_vectors.json` | `9da4afee01bda52b2a38dfe51f13a92c74ed1750` | `50ee07a6ba724b69b8a6859ddde613faa6de85eed526cf675e15049682beb5a8` | 38194 |
| `structure_key_derivation_vectors.json` | `2f214312c12912715679727b6f9229d0d1b9eb8f` | `2213f9d280df90b73e1fc3c0699ecba894641f0870d093d73b568cf4b6384101` | 58638 |

What it required here: `STRUCTURE_KEY_VERSION` 7, `MAX_OPERANDS` 16, a typed decline `TokenDecline::TooManyOperands { got }` (the 17-operand vector), and the pins in `tests/kiss_byte_match.rs` (positive 34 to 36, decline 27 to 29, the content pins of the two files it hashes). The derivation vectors (71) all match. The three files above supersede the rows in the older sections below.

### `dtype_manifest.json` re-vendored 2026-11-05 from KISS `e786097` (KISS#772, 0.7.11)

KISS noticed (board KISS#218) that only the `generated_from` member changed: it now names the emitting program
(`tools/kiss_dtypes.py --emit-manifest`, reading the `spec/classify.md` section 6.1 table) instead of `spec/classify.md`.
No entry, count or schema moved (`diff` against the previous copy shows that one line), and the value is not to be relied
on (KISS-CONFORM-6.3-0010 part c). Read at KISS `main` `b506222`; the blob is unchanged since `e786097`. Verified after
writing: `git hash-object` equals the KISS blob `129690fe20618e3c2b702c008e1e730369d72de9`, 0 CR bytes. The other two files
are unchanged (their rows below stand). `op_manifest.json` is not vendored here. The content pin in
`tests/kiss_byte_match.rs` moved with it (length 3,554 to 3,650, FNV-1a-64 `0x7592d2075f076940`).

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `129690fe20618e3c2b702c008e1e730369d72de9` | `8d7c480691e9054cb74e59d3ff92445ca69a078beb0aaeca4f2b97c4317eea36` | 3650 |

### Re-vendored 2026-10-28 from KISS `bafbe07` (MX element dtypes, unpopped-vocab 0.29.0)

Spans every KISS corpus commit since the previous copies (`86196f7` for the manifest and
key vectors, `026feba` for the derivation vectors): `9336a5b` (3 pair vectors, #662),
`07ccc96` (per-target vector-access byte cap, 6.8-0018, already adopted in #135),
`68dc233` (MX element rows `f4e2m1`/`f6e2m3`/`f6e3m2`, 6.1-0014..-0016) and `bafbe07`
(#713: `generated_from` names the emitting program; the never-moving `source_commit`
member is dropped). Verified after writing: each `git hash-object` equals the KISS blob
at `bafbe07`, 0 CR bytes.

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `7aa676d9324b800241ddcb31d294ddce8e70af0a` | `c1d6dc57cf588be8b951f8742ed0fdfc349f3945042803d85de10c0e0256ded1` | 3554 |
| `structure_key_vectors.json` | `05c7a99bff4451dad318393c3360ac254d598da1` | `dfc0f5c895213d3c99d4bb863ab5620f117b286e9b48ee2fdb39c16e7619b69e` | 36129 |
| `structure_key_derivation_vectors.json` | `313a03f0e0805f382e63801b943f34a0b2bf2529` | `800d0586d04058b715bdb0001a1b7d6a489d041e8de413f0ef36f5232193a16d` | 58638 |

What it required here: three `ElementKind` rows (`F4E2M1`, `F6E2M3`, `F6E3M2`; usable, not
reserved), the 24 → 27 token vocabulary, a typed decline `ElementDtypeAsAccumulator` for an
MX element in an accumulator position (token and derive sides, 6.1-0016), and 5 new
derivation vectors. The pins in `tests/kiss_byte_match.rs` moved with the artifact
(positive 28 → 34, decline 25 → 27, the `source_commit` assertion removed).

### Derivation vectors re-vendored 2026-10-16 from KISS `026feba` (conformance 0.4.4 proposed, #592)

KISS#592 corrected the `<acc>` warning text (the default is operand 0's dtype, not the weight's):
`ctr_weight_first_undeclared_accumulator_defaults_to_weight_dtype` is renamed `..._to_operand0_dtype` and
`ctr_weight_second_undeclared_accumulator_defaults_to_operand0_dtype` is added (62 -> 63 vectors). Both
match; the blob equals KISS's (`git hash-object`). The section below describes the `f88d389` copy.

### Derivation vectors re-vendored 2026-10-16 from KISS `f88d389` (conformance 0.4.3)

Only `structure_key_derivation_vectors.json` changed: 36 -> 62 vectors (15 `ctr` token vectors,
12 role-hint declines, `decline_contraction_out_of_scope` removed). `git hash-object` of the
copy equals the KISS blob `c241ac62…`; `structure_key_vectors.json` (`019f646f…`) and
`dtype_manifest.json` are unchanged at `f88d389`. Rows above name `f88d389` for the derivation
file and `86196f7` for the other two, whose blobs are identical at both commits.
The 27 new vectors this keyer does not yet match are pinned by name in `KNOWN_GAP`
(`tests/kiss_derivation_vectors.rs`); the test fails if one starts passing or a new one fails.

### Re-vendored 2026-10-16 from KISS `86196f7` (sk6)

KISS#588 (conformance 0.4.0): `sk5` → `sk6`, scale dtype keyed for quantized `ctr`
cells (§6.6-0022). Changed rows: KISS `docs/sk6-vector-changes.md`. Verified after
writing (each `git hash-object` equals the KISS blob at `86196f7`; 0 CR bytes):

| File | KISS blob | sha256 |
|---|---|---|
| `dtype_manifest.json` | `ab50a926…e315` | `2ee04def0ab925cda1eeb1346ead8f34b6a09a1f600fe4c3586092ed49145c03` |
| `structure_key_vectors.json` | `019f646f…b455` | `1ddde78c3ca0d9f4fe18307bd11d93ef7d443612949769a9b9c7971de2d0b035` |
| `structure_key_derivation_vectors.json` | `393138b0…f6c665f9` | `928379c18ee2631ac49542707e3b495751641eb468100b2400d7e78611a1124e` |


### Re-vendored 2026-10-14 from KISS `ff12265` (sk5)

The schema moved `sk4` → `sk5` (KISS#535, KISS#536): the 24 op-family codes
became the derived seven-class `cell_class`, `dequant_form` is keyed, and an own
extent-1 axis counts as stride 0. Verified after writing:

| File | sha256 | CR bytes | `git hash-object` = KISS blob |
|---|---|---|---|
| `dtype_manifest.json` | `d12a6a9dc7893f743a48be036b375d3865a4462832eca9e740ff5719f6ccd5f8` | 0 | yes |
| `structure_key_vectors.json` | `8368d9911a2a4f0895157dda2950ecd23d633d9781ce5ce116b670fad25b634e` | 0 | yes |
| `structure_key_derivation_vectors.json` | `5b75de430d1b7a7e749c6e2964ea1a1deba2ff40160c05074fe321280b8ade9d` | 0 | yes |

- **`structure_key_derivation_vectors.json` is new.** `kiss_byte_match.rs` proves
  the codec; `kiss_derivation_vectors.rs` proves the *derivation*, which a codec
  can pass while deriving the wrong cell. Only the vectors carrying
  `spec_golden` are spec-anchored; the rest are reference-deriver output.
- **The CRLF/LF hold below is lifted.** KISS measured both generators at
  `5b28bf5` as emitting 0 CR bytes, and the three blobs above are LF with the
  hashes shown. `dtype_manifest.json` is re-vendored here for that reason and
  because it carries `token_prefix: sk5`.

### How this copy was taken

Written with `git cat-file blob <commit>:<path> > <dest>`, **not** a checkout.
A checkout on Windows can CRLF-translate, and the point of vendoring is that
`diff` against the source is meaningful.

**Re-vendored 2026-10-02 from KISS `bc16715`**, after KISS#517 merged. That PR
reconciled KISS-Classify with Fuel's deriver (S1–S6, S15). Verified after writing:

| File | sha256 | CR bytes | `git hash-object` = KISS blob |
|---|---|---|---|
| `dtype_manifest.json` | `ddf12ec4a4f5d873d4bee6d6bb48532f00320b6c45dee42fe09244c2d735cb94` | 0 | yes |
| `structure_key_vectors.json` | `80fb85b3730df3f83b10506ae00473641ba8c9e42590555ae8cd91cd2353a36a` | 0 | yes |

What the refresh carried, and how each part was handled:
- **`f8e6m2` became reserved** (§6.1-0013). `ElementKind::is_reserved` now
  includes it, so a token naming it is a typed decline. This is breaking, and is
  why the refresh ships in 0.14.0, not a patch.
- **Vulkan vocabulary 4 → 5.** This was re-verified, not just bumped. V-15 adds
  three `<arith>` names (`i16`, `i64`, `f64`). This crate validates `vulkan:`
  tokens by grammar only, and the one Vulkan positive vector names none of the
  three. Every vector shared with the previous copy is byte-identical.
- **`target_match_vectors`** (§6.8-0002 discriminating pairs) are now asserted
  by `target_match_vectors_are_byte_exact`, as bare `TargetId`s and as whole keys.
- **New positive vector `gem_weight_role_discriminator`** (§6.6-0019)
  round-trips through the codec. Its *derivation* (weight-role `<wdt>`) is a
  separate gap, tracked on #31, because `structure_key` takes no role hints.

The previous copy (`dtype_manifest` from `19c3ad7`, vectors from `bea9416`) had
`sha256 = 619c834e…656e` for the vectors file.

The artifact is LF-clean and `.gitattributes`-enforced upstream, so a raw hash is
stable across platforms. Two sibling artifacts (`dtype_manifest.json`,
`op_manifest.json`) were **not** — their generators wrote files LF and stdout
CRLF-translated on Windows, i.e. the same generator producing different bytes by
output path. That was fixed upstream and the hold was lifted on 2026-10-14 (see above).

### Two commits, two meanings

**Historical (the member was dropped from the artifact in KISS#713, 2026-10-28).**
`structure_key_vectors.json` carried its own `source_commit: 19c3ad7`, which was
**not** the commit above and was **not** staleness. The table records where the
*artifact* was copied from (KISS `main`); `source_commit` records the *spec*
provenance the artifact was generated against. They differ because the artifact
landed after the spec anchor and `spec/` has not moved since.

`tests/kiss_byte_match.rs` used to assert the `source_commit` value; with the member
gone the content hash in `the_vendored_artifacts_are_the_revisions_this_leg_was_written_against`
is the only revision identity.

## Why these are here

`unpopped-vocab` is one of four independent implementations of the KISS
`structure_key` codec. Its §6.1 dtype vocabulary has to be *exactly* the closed
set KISS defines — same members, same spellings, same reserved flags — and the
failure mode when it isn't is silent: a token decodes under the wrong vocabulary
and means something else. Before sk4 this crate had drifted to a 22-member set
against KISS's 24, and nothing detected it, because both sides were prose that
a human had transcribed.

The manifest is machine-readable and generated from `spec/classify.md`, so the
comparison can be exact instead of careful. `tests/kiss_dtype_manifest.rs`
asserts equality **in both directions** against the vendored copy.

## Updating

1. Copy the file again, verbatim:

   ```sh
   git -C ../KISS show origin/main:conformance/corpus/dtype_manifest.json \
     > crates/unpopped-vocab/kiss/dtype_manifest.json
   ```

2. Update the commit in the table above.
3. Run `cargo test -p unpopped-vocab`. A vocabulary change surfaces as a **test
   failure naming the exact tokens that differ**, which is the point — the
   manifest is what tells you a schema event happened, not a message from
   someone who noticed.

## What the vendored copy does and does not prove

It proves this crate agrees with KISS **as of the recorded commit**. It cannot
notice that KISS has since moved: nothing here reaches the network, and a
vendored file is a snapshot by definition. Staleness is caught by re-copying at
each schema event — the manifest carries `structure_key_schema_version`, so a
copy taken from a newer schema fails the version assertion immediately rather
than quietly widening the set.

### Re-vendored 2026-11-26 from KISS `a9ad8cf` (0.24.0, `sk8`, union batch 1; board 501 "A" and board 515)

One re-vendor across KISS 0.19.0 to 0.24.0 (this crate was last vendored at `11407f7`, 0.18.0): the three files are copied verbatim from `a9ad8cf` (KISS#848), `git show a9ad8cf:conformance/corpus/<file>`.

| File | KISS blob | sha256 | bytes |
|---|---|---|---|
| `dtype_manifest.json` | `44731168f683df273e7cf16c91096d75fc994a67` | `9602ab304ff5c61db8dfc5af439cedbefaeef8433fe068d51c9935024c2fe022` | 4504 |
| `structure_key_vectors.json` | `74f327af4ca29bbc3397d41a42855b97b98032de` | `1e10c2e6d00de88b0d189d68c3d0da8e6b5d1072ae810c7d79cf972d4e2f73fd` | 43155 |
| `structure_key_derivation_vectors.json` | `c11f2bbbabd3f5928460b8bcec7a6be371d1a4ab` | `e8d5065dd35f3ac0da413fe7cb40e61b0ec0100bb600ecce86b9830b466118f4` | 79694 |

What it required here (plan E1a, `docs/design-union-batch1-consumer.md`): seven `ElementKind` rows appended after `F6E3M2` (`F128`, `I128`, `U128`, `I256`, `U256`, `F8E3M4`, `F8UE4M3`; tokens `f128`, `i128`, `u128`, `i256`, `u256`, `f8e3m4`, `f8ue4m3`, §6.1-0017 to -0020); the recognition set 27 to 34 and usable 24 to 31; `f8ue4m3` joins the scale types that decline at operand 0 (`ScaleDtypeAtOperand0`, vector `union_ue4m3_at_operand0_declines`); the `vulkan` vocabulary version pin 6 to 8 (KISS 0.19.0 and 0.21.0; this crate's byte-match leg runs `cuda` and the one `vulkan` vector, both still match). **Not built here, named:** four derivation vectors (`ctr_two_k_axes_product_8x16`, `ctr_three_k_axes_product_large`, `ctr_extra_k_axis_repeats_k_declines`, `ctr_extra_k_axis_is_m_declines`, §6.6-0023a, the K role set `ContractionRoles::k_more`) are listed in `KNOWN_GAP` of `tests/kiss_derivation_vectors.rs` and are plan phase E4.
