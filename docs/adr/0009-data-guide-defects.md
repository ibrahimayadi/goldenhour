---
status: proposed
date: 2026-12-02
decision-makers: Claude Code (proposed; for the owner's review at the M1 STOP)
---

# Treat DfT's data guide as authoritative but fallible: list every known defect, fail on new ones

## Context and Problem Statement

Spec §2 requires every coded field to be decoded programmatically from DfT's official data guide.
The 2025 edition of the guide (`dft-road-casualty-statistics-road-safety-open-dataset-data-guide-2025.xlsx`)
has these defects, each checked by hand on 2026-12-02:

1. **Five CSV columns are named differently in the guide**: three collision columns and two
   casualty columns, for example `enhanced_severity_collision` vs `enhanced_collision_severity`.
2. **`casualty_type` code 23 has two labels**: "Electric motorcycle rider or passenger" (2011
   specification) and "Personal Powered Transporter" (2024). The guide's own conversion sheet puts
   PPT riders on code 33, which the code list does not have.
3. **`vehicle.driver_distance_banding` code −1 has no label.**
4. **The conversion sheet names the road-surface block `weather_conditions`.** All eight rows
   carry the 2011 road-surface codes and labels (Dry, Wet or damp, Snow, Frost or ice, Flood,
   Oil or diesel, Mud). Applied as written, they would turn "Snowing + high winds" into the
   hazard "Oil or diesel".
5. **`vehicle_type` and `casualty_type` 90** ("Other vehicle + free text field") map to PPT
   (33) only when the free text says so. DfT does not publish that text.
6. **Some fields were recoded in the same column between specifications**:
   * `road_surface_conditions` 5 changed from "Flood over 3cm deep" to "Flood or standing water
     (over 3mm)";
   * `pedestrian_road_maintenance_worker` 2011 code 1 maps to 2024 code 3, which the code list
     still labels "Probable" (its 2011 meaning);
   * also `car_passenger` and `vehicle_type`.

The question: how do we decode programmatically without absorbing these errors silently?

## Decision Drivers

* No hand-typed code tables (spec §2).
* A wrong label or mapping must never pass silently, and a future edition with different
  defects must fail loudly.
* Each judgement about DfT's guide must be visible and reviewable.

## Considered Options

* **Reviewed-defect list:** an explicit list of each known defect in `ml/configs/codebook.yaml`,
  with strict validation of everything else.
* **Fuzzy validation:** label-similarity thresholds between the code list and the conversion
  sheet.
* **Hand-typed corrected tables.**

## Decision Outcome

Chosen option: **the reviewed-defect list**.

`goldenhour.data.codebook` enforces the following:

* Aliases must point at a real guide field, must not shadow one, and must not collide.
* A code with several labels must match the reviewed labels **exactly, in order**. The decoded
  label joins them ("… / …") so the ambiguity stays visible.
* An unlabelled coded row must be listed.
* Every conversion row must use a code that exists in the code list of both its historic and its
  target field. The exceptions are rows marked `-` (no counterpart, skipped), reviewed conditional
  rows (never applied) and reviewed target codes missing from the code list. Anything else fails.
* The road-surface block is moved to `road_surface_conditions` by an explicit correction.
* `Codebook.respecified_fields()` lists the fields recoded in place. Their decoded labels are for
  validation and exploration only; models use codes harmonised per specification (M2).

A listed defect that disappears from the guide also fails parsing, so the list never goes stale.

### Consequences

* Good, because every deviation from the guide is one reviewed line in a config file.
* Good, because a new guide edition with different defects stops the pipeline instead of
  changing labels silently.
* Bad, because a new guide edition needs a manual review before the pipeline runs.
* Bad, because the meaning of the recoded fields depends on the specification. The data contracts
  (#5) and the EDA must check which codes each year actually uses before any harmonisation.

### Confirmation

`ml/tests/test_codebook.py` covers every rule above on a fixture guide. A further test parses the
real downloaded guide with the repository config. It runs wherever the data is downloaded and is
skipped in CI, where no data exists.

## Pros and Cons of the Options

### Fuzzy validation

* Bad, because it needs a magic threshold. Real near-misses ("Unknown (self rep only)" vs
  "unknown (self reported)") score low, while some wrong rows would score high.

### Hand-typed tables

* Bad, because they break spec §2 and drift from DfT's releases.

## More Information

Issue #4, PR #47 review. Spec §2 ("Codebook"). CLAUDE.md rule 4 (reality beats the spec; tell the
owner).
