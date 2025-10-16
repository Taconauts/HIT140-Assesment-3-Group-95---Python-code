import os
from datetime import datetime

# ++             ++
# REPORT WRITER
# ++             ++
# - Saves all printed output into a timestamped text file.

class ReportWriter:
    def __init__(self, text):
        self.text = text
        self.output_dir = "output"
        os.makedirs(self.output_dir, exist_ok=True)

    # ++             ++
    # SAVE SUMMARY TXT
    # ++             ++
    def save_summary(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        filename = f"summary_{timestamp}.txt"
        path = os.path.join(self.output_dir, filename)

        # - Write as UTF-8 to avoid UnicodeEncodeError
        with open(path, "w", encoding="utf-8", errors="ignore") as f:
            f.write(self.text)

        # - Print confirmation to console
        print(f"[ReportWriter] Summary saved to: {path}")
