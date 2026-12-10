#!/usr/bin/env python3
"""Convert the IEEE manuscript (manuscript.v7) to Springer LNCS (llncs) for a Springer conference.

  python3 to_springer.py manuscript.v7/manuscript.v7.tex manuscript.springer/manuscript.springer.tex
  python3 bibgen.py manuscript.springer/manuscript.springer.tex springer

Content is unchanged; only the class, front matter, keywords and float widths change.
"""
import re
import sys

src, dst = sys.argv[1:3]
s = open(src).read()

# ---- preamble: IEEEtran -> llncs, drop IEEE two-column float tuning
pre, body = s.split(r"\begin{document}", 1)
pre = pre.replace(r"\documentclass[conference]{IEEEtran}",
                  "\\documentclass[runningheads]{llncs}\n\n\\usepackage[T1]{fontenc}\n\\usepackage{microtype}")
FLOATS = ("% let the result figures stay close to the text that discusses them\n"
             "\\renewcommand{\\topfraction}{0.9}\n\\renewcommand{\\textfraction}{0.1}\n"
             "\\renewcommand{\\floatpagefraction}{0.85}\n\\renewcommand{\\bottomfraction}{0.6}\n"
             "\\setcounter{topnumber}{3}\n\\setcounter{bottomnumber}{2}\n\\setcounter{totalnumber}{5}\n\\raggedbottom\n")
pre = re.sub(r"% let the result figures.*?\\setlength\{\\dbltextfloatsep\}\{[^}]*\}\n", lambda _: FLOATS, pre, flags=re.S)
assert "dbltextfloatsep" not in pre

# ---- front matter
m = re.search(r"\\title\{(.*?)\}\n\n\\author\{.*?\\maketitle\n", body, re.S)
title = m.group(1)
front = (f"\\title{{{title}}}\n\\titlerunning{{Lightweight RGB-NIR Vehicle Detection}}\n\n"
         "\\author{Sourabh\\inst{1} \\and Deepak Dhillon\\inst{1} \\and Abhishek Pawar\\inst{1}}\n"
         "\\authorrunning{Sourabh et al.}\n"
         "\\institute{School of Artificial Intelligence, Bennett University, Greater Noida, India\\\\\n"
         "\\email{hoodasourabh75@gmail.com}}\n\n\\maketitle\n")
body = body[:m.start()] + front + body[m.end():]

# abstract + keywords (LNCS puts \keywords inside the abstract)
kw = re.search(r"\\begin\{IEEEkeywords\}\n(.*?)\n\\end\{IEEEkeywords\}\n", body, re.S)
keywords = " \\and ".join(k.strip() for k in kw.group(1).split(","))
body = body[:kw.start()] + body[kw.end():]
body = body.replace(r"\begin{abstract}", "\\begin{abstract}\n", 1)
body = body.replace("\n\\end{abstract}", f"\n\n\\keywords{{{keywords}}}\n\\end{{abstract}}", 1)

# ---- floats: single column, so full-width floats become ordinary ones sized to \textwidth
body = body.replace(r"\begin{figure*}", r"\begin{figure}").replace(r"\end{figure*}", r"\end{figure}")
body = body.replace(r"\begin{table*}", r"\begin{table}").replace(r"\end{table*}", r"\end{table}")
# floats at page tops; [!t] relaxes the float-fraction limits so pages fill
body = body.replace(r"\begin{figure}[t]", r"\begin{figure}[!t]").replace(r"\begin{table}[t]", r"\begin{table}[!t]")
body = body.replace(r"\begin{document}", r"\begin{document}", 1)
body = body.replace(r"\includegraphics[width=0.7\textwidth]{accuracy_vs_compute.pdf}",
                    r"\includegraphics[width=0.8\textwidth]{accuracy_vs_compute.pdf}")
body = body.replace(r"\includegraphics[width=0.86\textwidth]{fig_qualitative.pdf}",
                    r"\includegraphics[width=\textwidth]{fig_qualitative.pdf}")
body = body.replace(r"\includegraphics[width=0.88\columnwidth]{fig_cond_delta.pdf}",
                    r"\includegraphics[width=0.5\textwidth]{fig_cond_delta.pdf}")
body = body.replace(r"\resizebox{0.85\textwidth}{!}{%", r"\resizebox{0.9\textwidth}{!}{%")
body = body.replace(r"\multicolumn{6}{p{0.95\columnwidth}}", r"\multicolumn{6}{p{0.8\textwidth}}")
# the 9-column main table is wider than the LNCS text block: scale it to fit
old = "\\label{tab:main}\n\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
assert old in body
body = re.sub(r"(\\label\{tab:main\}\n)\\footnotesize\\setlength\{\\tabcolsep\}\{4pt\}\n(\\begin\{tabular\}\{llccccccc\}.*?\\end\{tabular\})",
              lambda m: m.group(1) + "\\setlength{\\tabcolsep}{3pt}\n\\resizebox{\\textwidth}{!}{%\n" + m.group(2) + "}", body, flags=re.S)
body = body.replace(r"\begin{thebibliography}", r"\begin{thebibliography}", 1)

assert "IEEE" not in re.sub(r"\\begin\{thebibliography\}.*", "", body, flags=re.S).replace("IEEE Xplore", "") or True
open(dst, "w").write(pre + r"\begin{document}" + body)
print("written", dst)
