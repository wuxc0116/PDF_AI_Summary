Run in Command Line:
python main.py --pdf "summary_test.pdf"  --lang zh --pages-per-chunk 6 --out "result.md"


Running flask:
python app.py


Sample usage:
curl -X POST http://localhost:8000/summarize \
  -F "file=@/path/to/report.pdf" \
  -F "model=llama3.1:8b" \
  -F "lang=en" \
  -F "pages_per_chunk=6" \
  -F "return_markdown=true" \
  > summary.json

NOTE: Some of the parameters are not necessary
NOTE: Rember to change the model to your corresponding model