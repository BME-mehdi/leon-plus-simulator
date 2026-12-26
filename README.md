# LEON PLUS Anesthesia Workstation Simulator

Internship project (stage, 2026). It is a physics-based simulator of an anesthesia workstation,
inspired by the Löwenstein LEON PLUS. The ventilator firmware, the circle breathing circuit and
the patient's lungs are solved together as one coupled system of ODEs. Every value on screen is
computed from those equations; nothing is replayed from recorded data.

![LEON PLUS front panel with pressure, flow and volume curves](rapport/leon_gui_curves.png)

> **Status:** training and research simulator. The implementation is verified against
> analytical solutions and conservation laws (101 automated tests, plus the Julia parity check). It has **not** been
> validated against real patients or test-lung measurements and is not medical-device software.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Optional X-ray personalisation (chest X-ray → patient-specific lung):
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu && pip install torchxrayvision pydicom`.
The model weights are downloaded on first use.

Optional CT personalisation (NIfTI or zipped DICOM series → patient-specific 3D lung lobes):
`pip install torch TotalSegmentator nibabel dicom2nifti scikit-image`.
TotalSegmentator downloads its model weights on first use. GPU acceleration is used when available;
CPU inference uses its faster lower-resolution model and can take several minutes.

Optional Julia engine: install Julia ≥ 1.10, then `julia -e 'using Pkg; Pkg.add(["ZMQ", "JSON"])'`.

## Run

| What | Command |
|---|---|
| LEON PLUS front panel (live GUI, all modes, schematic tab) | `python leon_gui.py` |
| Headless run with waveform + loop plots (Mode A) | `python leon_plant.py --mode PCV --R 10 --C 30 --effort 4` |
| Mathematical response lab: step, impulse, sine, Bode… (Mode B) | `python respiratory_lab.py all --save` |
| Test suite (~3 min) | `python -m unittest test_components test_respiratory test_schematic test_twin test_cxr` |
| Same, plus the real-image check | `CXR_SAMPLE=<chest X-ray.jpg/.dcm> python -m unittest test_cxr` |
| Analyse one X-ray from the command line | `python cxr_ingest.py <file>` |
| Python ↔ Julia parity (starts the Julia server itself) | `python -m unittest test_julia_parity` |

**GUI overview:**
- **Ventilation modes:** VCV, PCV, S-PCV, PSV, SIMV, MAN/SPONT, HLM, MON.
- **Tabs:**
  - *Curves:* pressure, flow and volume waveforms
  - *Schematic:* live circuit with gas particles, valves and a hover/click inspector
  - *Trend Curves* and *Trend Tab*
  - *Alarm log*, with alarm reset
  - *Twin:* 3D lung digital twin. *Upload chest X-ray* runs the AI and opens a review dialog where a physician edits and confirms the non-aerated fraction per zone. *Connect twin patient* then builds that patient's lung (or a population tree without an X-ray) and swaps it in as a hidden simulated patient with agent uptake
  - CT path: *Upload CT* accepts a `.nii`, `.nii.gz`, or ZIP containing DICOM CT slices. For ZIPs with multiple series, select the chest series. TotalSegmentator segments five lobes and trachea; review three orthogonal overlays and the 3D fit, enter the reviewer name, and confirm before connecting. Confirmed cases and the original file are stored under `twin_data/`; *Load saved CT* reuses them without rerunning segmentation.
  - *Option:* trigger sensitivity, apnea time, alarm limit, APL, sevoflurane, N₂O, O₂ flush
- **Bottom row:** patient resistance, compliance and breathing effort, FiO₂ and fresh-gas flow.

## Files

| File | Role |
|---|---|
| `constants.py`, `utils.py` | physical constants, unit conversions |
| `physics.py` | gas mixtures, gas nodes, valves, CO₂ absorber, RK4 step |
| `lung.py` | patient mechanics `Paw + Pmus = R·V̇ + Pel(V)` and the prescribed muscle effort |
| `components.py` | mixer, vaporizer, circle circuit, patient, the coupled plant (`AnesthesiaMachinePlant`) |
| `leon_control.py` | ventilator firmware: modes, triggers, alarms, monitoring values |
| `leon_gui.py` | interactive LEON PLUS front panel |
| `circuit_schematic.py` | live 2D circuit schematic (GUI tab) |
| `leon_plant.py` | headless simulation runner + plots |
| `respiratory_lab.py` | Mode B: excitations, transfer functions, Bode, identification |
| `airway_tree.py` | 23-generation Weibel airway tree sized to height/sex/age, tree-derived Rohrer resistance, smooth-muscle tone |
| `anesthetic.py` | sevoflurane uptake into blood/tissues (perfusion compartments) and bronchodilation (tone vs MAC) |
| `digital_twin.py` | lung digital twin fed only by machine signals (`VirtualLeonLink`): per-breath mechanics fit, tone and cardiac-output inference, predictions |
| `cxr_ingest.py` | chest X-ray connector + AI: DICOM/PNG loading with physical scale, TorchXRayVision lung/trachea segmentation and findings, case storage in `twin_data/` |
| `ct_ingest.py`, `patient_ct.py` | optional CT ingestion, TotalSegmentator lobe masks, reviewable case storage and 3D volume-filling airway geometry |
| `patient_lung.py` | patient lung from the X-ray: 3D envelope, TLC/anaesthetised FRC, volume-filling airway tree, 8 regions, regional mechanics |
| `airway_view.py` | "Twin" GUI tab: 3D airway tree coloured by the twin's estimates |
| `physics.jl`, `components.jl`, `julia_server.jl`, `zmq_plant_client.py` | the same engine in Julia, reachable over ZMQ |
| `test_*.py` | verification suite (unittest) |
| `rapport/` | internship report (`main.tex`, `main.pdf`, French) and defence slides (`presentation/`) |

## X-ray personalised twin: scope and limits

The X-ray says **where** (lung shape, left/right split, which zones are not aerated); the ventilator says **how much** (compliance and resistance, fitted every breath). Outputs:
- anaesthetised FRC and aerated FRC;
- driving pressure, and the strain of the aerated lung ("baby lung"). It is the same in every aerated region when compliance follows aerated volume;
- per-region share of the tidal volume;
- maximum VT within the strain and driving-pressure limits.

Limits:
- **Frontal view only.** Depth is a prior (elliptical sections). Even CT-pretrained deep learning gets about ±0.5–0.7 L on TLC from PA films, so the image TLC is blended with the ERS prediction. PNG/JPEG has no physical scale: shape only.
- **AI localisation is coarse.** Zone involvement is a suggestion that a physician must confirm.
- **Thresholds are advisory policy values.** Driving pressure 15 cmH₂O; strain 1.5 (lower bound of 1.5–2, from pig data).
- **One mixed alveolar gas compartment.** No shunt or V/Q mismatch.
- **Not validated** against CT, EIT or patients. Research use only.
- `twin_data/` holds patient images and is git-ignored.

## CT personalised twin: scope and limits

- CT provides anatomy and lobe geometry only; global respiratory mechanics continue to be fitted from workstation signals.
- CT lung volume and FRC use scan volume plus demographic reference equations, so scan respiratory phase and segmentation affect the estimate.
- Segmentation requires physician confirmation. The CT path is research use only and has not been validated against patients or physical test lungs.
- `twin_data/` stores the uploaded CT and derived case locally; it is git-ignored.
