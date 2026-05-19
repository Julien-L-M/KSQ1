### KSQ1

This repository contains the Python codes used for the KSQ1 (Key Scientific Questions 1) project.

This repository is structured in: 
  1. main.py, the principal python script
  2. QC_L1_functions.py, the python script containing the different functions used in main.py
  3. required_libraries.txt, which contains all the libraries necessary for the the two python scripts. The user should install them in bash using "pip install -r required_libraries.txt".
  4. Data/ folder which will contains the NetCDF files downloaded with the execution of main.py

### Installation

1. Clone the respository with bash: "git clone https://github.com/Julien-L-M/KSQ1.git"
2. Inside the repository folder created, create a Python virtual environment: "python -m venv .venv"
3. Activate the virtual environment: ".venv\Scripts\activate"
4. Install the python required libraries: "pip install -r required_libraries.txt"

### How to use

1. Change the "file_name" value in main.py with the name of the ERDDAP dataset investigated
2. Run main.py
