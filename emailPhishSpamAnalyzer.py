import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split #to split the training and test sets according to specified proportions
from sklearn.feature_extraction.text import CountVectorizer #counts words in texts and converts them into a numerical word frequency matrix.
from sklearn.naive_bayes import MultinomialNB #performs probabilistic classification based on word counts.
from sklearn.metrics import accuracy_score #measures how well the predictions match the actual labels.
import numpy as np


def normalizeLabels(labelSeries):
    # Normalize strings (lowercase, trimmed) so '0'/'ham' -> 0, '1'/'phish' -> 1, and '2'/'spam' -> 2 map cleanly into a unified target
    cleaned = labelSeries.astype(str).str.strip().str.lower()
    labelMap = {
        "0": 0,
        "ham": 0,
        "1": 1,
        "phish": 1,
        "phishing": 1,
        "2": 2,
        "spam": 2,
    }
    mapped = cleaned.map(labelMap)
    if mapped.isna().any():
        unknown = labelSeries[mapped.isna()].unique().tolist()
        raise ValueError(f"Unrecognized label values: {unknown}")
    return mapped.astype(int)

def runSpamAnalysis(filePath, chunkSize=25000):
    # Peek header columns first so text and label columns can be resolved before chunked reading
    headerDf = pd.read_csv(filePath, encoding="latin-1", nrows=5)
    print(headerDf.head())

    # Resolve text and label columns flexibly across datasets (e.g. text/label, spam.csv, or mail_data.csv)
    textCol = next((c for c in ["text", "Message", "message", "body"] if c in headerDf.columns), headerDf.columns[-1])
    labelCol = next((c for c in ["label", "spam", "Category", "category"] if c in headerDf.columns), headerDf.columns[0])

    # Read and clean in chunks to avoid loading huge CSVs all at once and drop missing/blank rows
    cleanedChunks = []
    for chunk in pd.read_csv(filePath, encoding="latin-1", usecols=[textCol, labelCol], chunksize=chunkSize):
        validChunk = chunk.dropna(subset=[textCol, labelCol]).copy()
        validChunk[textCol] = validChunk[textCol].astype(str)
        validChunk = validChunk[validChunk[textCol].str.strip() != ""]
        if validChunk.empty:
            continue
        validChunk["normalizedLabel"] = normalizeLabels(validChunk[labelCol])
        cleanedChunks.append(validChunk[[textCol, "normalizedLabel"]])

    if not cleanedChunks:
        raise ValueError("No valid rows remained after cleaning missing or empty texts.")

    df = pd.concat(cleanedChunks, ignore_index=True)
    x = df[textCol]
    y = df["normalizedLabel"]
    print(y.value_counts())

    xTrain, xTest, yTrain, yTest = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)
    #divides the data into 80% training and 20% testing; Fixes the division with random_state=42, preserves class proportions with stratify=y.

    print("Number of training emails:", len(xTrain))
    print("Number of test emails:", len(xTest))

    vectorizer = CountVectorizer()
    xTrainVec = vectorizer.fit_transform(xTrain)
    xTestVec = vectorizer.transform(xTest)
    print("Training matrix dimension:", xTrainVec.shape) #dimensions of the training matrix (number of emails, number of unique words)

    model = MultinomialNB()
    model.fit(xTrainVec, yTrain)
    yPrediction = model.predict(xTestVec)#produces class predictions (0: ham, 1: phish, 2: spam) for emails in the test set.
    accuracy = float(np.round(accuracy_score(yTest, yPrediction) * 100, 2))
    print("Accuracy:", accuracy, "%")

    labelNames = {0: "ham", 1: "phish", 2: "spam"}
    classesPresent = list(model.classes_)

    # Find all misclassified emails in the test set and count every actual -> predicted category pair
    errorMask = yTest.to_numpy() != yPrediction
    errorIndices = yTest.index[errorMask]

    # Pre-populate all possible actual -> predicted error pairs so zero-count pairs are also visible
    errorCategoryCounts = {}
    for actualId in [0, 1, 2]:
        for predId in [0, 1, 2]:
            if actualId != predId:
                pairKey = f"{labelNames[actualId]} ({actualId}) -> {labelNames[predId]} ({predId})"
                errorCategoryCounts[pairKey] = 0

    featureNames = vectorizer.get_feature_names_out() #retrieves all the words learned by the vectorizer as an array.
    analyzer = vectorizer.build_analyzer()#takes an analysis function that breaks text down into words using the same rules

    # Build log-probability difference dictionaries per target class (1: phish, 2: spam) relative to ham (0) when available
    classScoreDicts = {}
    if 0 in classesPresent:
        hamLogProb = model.feature_log_prob_[classesPresent.index(0)]
        for clsIdx in [1, 2]:
            if clsIdx in classesPresent:
                clsLogProb = model.feature_log_prob_[classesPresent.index(clsIdx)]
                classScoreDicts[clsIdx] = dict(zip(featureNames, clsLogProb - hamLogProb))

    errorDetails = []
    for idxNumber, sampleIdx in enumerate(errorIndices, start=1): #numbers each misclassified email starting from 1 and examines them one by one.
        mail = str(xTest.loc[sampleIdx])
        actualLabel = int(yTest.loc[sampleIdx])
        predLabel = int(yPrediction[errorMask][idxNumber - 1])

        actualName = labelNames.get(actualLabel, str(actualLabel))
        predName = labelNames.get(predLabel, str(predLabel))
        errorPairKey = f"{actualName} ({actualLabel}) -> {predName} ({predLabel})"
        errorCategoryCounts[errorPairKey] = errorCategoryCounts.get(errorPairKey, 0) + 1

        # Use predicted class score dictionary if available; fallback to spam/phish score dictionary
        scoreLookup = classScoreDicts.get(predLabel) or classScoreDicts.get(2) or classScoreDicts.get(1) or {}
        tokens = analyzer(mail)

        matched = [ #selects the unique words in the mail that are found in the dictionary and have a positive dominance score (> 0).
            (tok, scoreLookup[tok])
            for tok in set(tokens)
            if tok in scoreLookup and scoreLookup[tok] > 0
        ]

        matched.sort(key=lambda item: item[1], reverse=True) #sorts dominance scores from highest to lowest.

        topWords = ", ".join([f"{w} ({s:+.2f})" for w, s in matched[:6]]) #converts the top 6 words with the highest scores—along with their respective scores—into a readable text format.
        textSummary = mail[:220].replace("\n", " ").replace("\r", " ")

        print(f"\n--- Misclassified Email #{idxNumber} [{errorPairKey}] ---")
        print("Words with a high dominance score:", topWords)
        print("Text summary:", mail[:250])

        errorDetails.append({
            "index": idxNumber,
            "actualLabel": actualLabel,
            "predLabel": predLabel,
            "actualName": actualName,
            "predName": predName,
            "errorPairKey": errorPairKey,
            "topWords": topWords if topWords else "None",
            "textSummary": textSummary,
        })

    print("\nError counts by category pair:", errorCategoryCounts)

    return {
        "fileName": Path(filePath).name,
        "totalRows": len(df),
        "trainCount": len(xTrain),
        "testCount": len(xTest),
        "vocabSize": xTrainVec.shape[1],
        "accuracy": accuracy,
        "errorCount": len(errorDetails),
        "errorCategoryCounts": errorCategoryCounts,
        "errorDetails": errorDetails,
    }

def buildMarkdownReport(analysisResult):
    lines = [
        "# Email Classification and Error Analysis Report\n\n",
        f"- **Dataset:** {analysisResult['fileName']} ({analysisResult['totalRows']} rows)\n",
        f"- **Train / Test Split:** {analysisResult['trainCount']} / {analysisResult['testCount']} (Vocabulary: {analysisResult['vocabSize']})\n",
        f"- **Accuracy:** {analysisResult['accuracy']}%\n",
        f"- **Total Misclassifications:** {analysisResult['errorCount']}\n\n",
        "## Misclassification Counts by Category Pair\n\n",
    ]
    for pairKey, pairCount in analysisResult["errorCategoryCounts"].items():
        lines.append(f"- **{pairKey}:** {pairCount}\n")

    lines.append("\n## Misclassified Emails and Trigger Words\n\n")
    for item in analysisResult["errorDetails"]:
        lines.append(f"### Error #{item['index']}: {item['errorPairKey']}\n")
        lines.append(f"- **Top Trigger Words:** {item['topWords']}\n")
        lines.append(f"- **Text Summary:** {item['textSummary']}\n\n")
    return "".join(lines)


class SpamAnalyzerApp:
    def __init__(self, rootWindow):
        self.rootWindow = rootWindow
        self.rootWindow.title("Email Classifier & Error Analyzer (Ham / Phish / Spam)")
        self.rootWindow.geometry("880x660")
        self.lastResult = None

        topFrame = tk.Frame(rootWindow, padx=12, pady=10)
        topFrame.pack(fill=tk.X)

        self.selectBtn = tk.Button(topFrame, text="Select CSV & Analyze", command=self.selectAndAnalyze)
        self.selectBtn.pack(side=tk.LEFT)

        self.saveBtn = tk.Button(topFrame, text="Save Report (.md)", command=self.saveReport, state=tk.DISABLED)
        self.saveBtn.pack(side=tk.LEFT, padx=(8, 0))

        self.statusLabel = tk.Label(topFrame, text="No dataset loaded yet.", anchor="w", padx=12)
        self.statusLabel.pack(side=tk.LEFT, fill=tk.X, expand=True)

        metricsFrame = tk.Frame(rootWindow, padx=12, pady=4)
        metricsFrame.pack(fill=tk.X)

        self.accuracyVar = tk.StringVar(value="Accuracy: -")
        self.errorVar = tk.StringVar(value="Total Errors: -")
        self.splitVar = tk.StringVar(value="Train / Test / Vocab: -")

        tk.Label(metricsFrame, textvariable=self.accuracyVar, font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=(0, 18))
        tk.Label(metricsFrame, textvariable=self.errorVar, font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=(0, 18))
        tk.Label(metricsFrame, textvariable=self.splitVar).pack(side=tk.LEFT)

        breakdownFrame = tk.LabelFrame(rootWindow, text="Errors by Category Pair (Actual -> Predicted)", padx=10, pady=6)
        breakdownFrame.pack(fill=tk.X, padx=12, pady=(4, 6))

        self.breakdownVar = tk.StringVar(value="No error breakdown yet.")
        tk.Label(breakdownFrame, textvariable=self.breakdownVar, justify=tk.LEFT, anchor="w", font=("Consolas", 9)).pack(fill=tk.X)

        self.outputArea = scrolledtext.ScrolledText(rootWindow, wrap=tk.WORD, padx=10, pady=10, font=("Consolas", 10))
        self.outputArea.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 12))

    def selectAndAnalyze(self):
        filePath = filedialog.askopenfilename(
            title="Select Email CSV Dataset",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not filePath:
            return

        try:
            self.statusLabel.config(text=f"Analyzing {Path(filePath).name}...")
            self.rootWindow.update_idletasks()

            analysisResult = runSpamAnalysis(filePath)
            self.lastResult = analysisResult
            self.saveBtn.config(state=tk.NORMAL)

            self.statusLabel.config(text=f"Loaded: {analysisResult['fileName']}")
            self.accuracyVar.set(f"Accuracy: {analysisResult['accuracy']}%")
            self.errorVar.set(f"Total Errors: {analysisResult['errorCount']}")
            self.splitVar.set(
                f"Train / Test / Vocab: {analysisResult['trainCount']} / {analysisResult['testCount']} / {analysisResult['vocabSize']}"
            )

            breakdownLines = [
                f"{pairKey}: {pairCount}"
                for pairKey, pairCount in analysisResult["errorCategoryCounts"].items()
            ]
            self.breakdownVar.set("   |   ".join(breakdownLines))

            self.outputArea.delete("1.0", tk.END)
            for item in analysisResult["errorDetails"]:
                block = (
                    f"--- Misclassified Email #{item['index']} [{item['errorPairKey']}] ---\n"
                    f"Top Trigger Words: {item['topWords']}\n"
                    f"Text Summary: {item['textSummary']}\n\n"
                )
                self.outputArea.insert(tk.END, block)

            if not analysisResult["errorDetails"]:
                self.outputArea.insert(tk.END, "No misclassified emails found in the test set.\n")

        except Exception as exc:
            messagebox.showerror("Analysis Error", str(exc))
            self.statusLabel.config(text="Analysis failed.")

    def saveReport(self):
        if not self.lastResult:
            return
        savePath = filedialog.asksaveasfilename(
            title="Save Markdown Report",
            initialfile="report.md",
            defaultextension=".md",
            filetypes=[("Markdown files", "*.md"), ("Text files", "*.txt")],
        )
        if not savePath:
            return

        markdownText = buildMarkdownReport(self.lastResult)
        with open(savePath, "w", encoding="utf-8") as reportFile:
            reportFile.write(markdownText)
        messagebox.showinfo("Saved", f"Report saved to {savePath}")


if __name__ == "__main__":
    rootWindow = tk.Tk()
    appInstance = SpamAnalyzerApp(rootWindow)
    rootWindow.mainloop()