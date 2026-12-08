Here is a clean README.md tailored to your channel\_check project based on the files, batch runner, and tests we worked on. Adjust any module names, CLI flags, or threshold details to match your exact repository layout.







Markdown

\# channel\_check



Signal integrity analysis and compliance checking tool for 4-port single-ended Touchstone (`.s4p`) channel data, including single-ended to mixed-mode S-parameter conversion and pass/fail evaluation against `config.yml`.



\## Project Structure



```text

channel\_check/

├── config.yml

├── pyproject.toml

├── run\_channel\_check.bat

├── src/

│   └── channel\_check/

│       ├── \_\_init\_\_.py

│       ├── compliance.py

│       ├── diff\_metrics.py

│       ├── run\_check.py

│       └── touchstone\_io.py

└── tests/

&#x20;   └── test\_diff\_metrics.py





Setup

Install the project in editable mode with development dependencies from the project root:







PowerShell

python -m pip install -e ".\[dev]"





If you use scikit-rf (skrf) to load Touchstone files, make sure "scikit-rf" is listed under \[project] -> dependencies in pyproject.toml before installing.

Running Channel Checks

Using the Windows Batch Script (run\_channel\_check.bat)

Run interactively using config.yml:







DOS

.\\run\_channel\_check.bat





Run on a specific .s4p file:







DOS

.\\run\_channel\_check.bat "data\\board\_rev\_a.s4p"





Run on a specific .s4p file with a custom part/board name:







DOS

.\\run\_channel\_check.bat "data\\board\_rev\_a.s4p" "PCIe\_Gen5\_Lane0"





Running Directly With Python







PowerShell

$env:PYTHONPATH = "src"

python src\\channel\_check\\run\_check.py





Touchstone Formats \& Units

Touchstone formats (DB, MA, RI): Touchstone files can represent S-parameters in decibels + angle (DB), linear magnitude + angle (MA), or real + imaginary (RI), with angles in degrees. Convert entries to complex S-parameters before computing mixed-mode transforms or channel metrics.

Linear vs. dB scale: Keep linear magnitude comparisons (0.0 for zero/floor, 1.0 for an ideal lossless thru) separate from decibel conversions (20 \* log10(...) with explicit floor/zero handling so underflow values do not silently mix linear and dB units).

Running Tests

Run the test suite from the project root with src on PYTHONPATH:







PowerShell

$env:PYTHONPATH = "src"

python -m pytest -v





Configuration

Update config.yml to configure channel limits, frequency ranges, and check thresholds used by run\_check.py and compliance.py.







<FollowUp label="Want me to customize this README with your actual CLI arguments and config.yml options?" query="Customize README.md using my actual run\_check.py arguments, config.yml thresholds, and diff\_metrics.py functions."/>







