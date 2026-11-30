import nbformat as nbf, os, sys
src = open(sys.argv[1]).read()
nb = nbf.v4.new_notebook()
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
               "colab": {"provenance": [], "name": os.path.basename(sys.argv[2])}, "accelerator": "GPU"}
nb.cells = [nbf.v4.new_code_cell(src)]
nbf.validate(nb); nbf.write(nb, sys.argv[2]); print("ok", len(src.splitlines()), "lines")
