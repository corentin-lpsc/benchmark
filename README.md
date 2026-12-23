CLI usage example for the library
=================================

$ benchCOO -s results.txt -N 1000 # saves the benchmarks to a text file for 50, 100, 200, and 1000 non-zero elements using default matrix dimensions

$ benchCOO -pN 20000 --noCOOPure # plots the benchmark results up to 20000 nnz and does not save the results

Details of available arguments:
s : saves the benchmark report
N : maximum number of nnz, with steps 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, truncated at N, with N as the final point
p : plots, displays, and saves a JPG of the graphs
o : creates a PNG file of the graphs
noCOOPure : excludes matCOOPure from the benchmark

Installation:

$ cd path/to/sources

$ pip install .


Build the documentation after installation:

$ pip install sphinx

$ python -m sphinx -b html doc/source doc/build/html
