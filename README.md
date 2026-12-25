
 Explanation (TASK - 1)

• import tiktoken: Brings in OpenAI's official tool that chops text into tokens.
• encoding = tiktoken.encoding_for_model("gpt-4o-mini"): Different AI models chop words slightly differently. This line loads the exact chopping rules used by gpt-4o-mini.
• tokens = encoding.encode(sample_text): Feeds your sentence into the tokenizer. Because AI models only read numbers, .encode() converts each word piece into its secret ID number (like [35353, 18183, ...]).
• len(tokens): Counts how many token pieces your sentence was broken into.
• [encoding.decode([t]) for t in tokens]: Turns those secret ID numbers back into readable text pieces one by one so you can visually see where the AI sliced your sentence.



Task 2 

Q.1 What do f"..." and :.8f mean in print()?

• f"..." (Formatted String / f-string): Putting f right before the quotes lets you inject Python variables directly inside {curly braces} within your text.
	• Without f: print("Tokens: {input_tokens}") literally prints {input_tokens}.
	• With f: print(f"Tokens: {input_tokens}") prints Tokens: 10.
• :.8f (8 Decimal Places): Because 10 tokens cost a tiny fraction of a penny (0.0000015), standard Python prints it in confusing scientific notation (1.5e-06). Writing :.8f tells Python: "Format this as a normal floating-point decimal number with 8 digits after the decimal point" so it displays cleanly as $0.00001830.




task 4


Q.2 Why gpt-4o-mini instead of gemini-3.5-flash?

• tiktoken is built by OpenAI, so it only recognizes OpenAI model names (like gpt-4o or gpt-4o-mini). If you pass "gemini-3.5-flash" into tiktoken, it will throw an error because Google uses its own tokenizer!
• People use gpt-4o-mini in tutorials simply because it's cheap, fast, and supports OpenAI's newest o200k_base tokenizer.
• (If you want to count tokens specifically for Gemini models, Google provides client.models.count_tokens(model="gemini-2.5-flash", contents=prompt) inside the google-genai library).




task 4, 
(the one where we exeed the prompt size beyond the context window)


• from google.genai.errors import ClientError: Imports Google's official error class for client-side mistakes (bad inputs, invalid keys, or exceeding token limits).
• "hello " * 1_200_000: Multiplies the string "hello " 1.2 million times to create ~1.2 million tokens—intentionally pushing past gemini-2.5-flash's 1,048,576-token context window.
• try: ... except ClientError as e:: Normally, an API error halts execution with a red traceback wall. Wrapping the call in try / except catches the error cleanly, saves the server's explanation inside the variable e, and prints why the model rejected the prompt before generating a single word.




# W2: LLM Concepts Primer (`02-llm-basics`)

## Overview
This module covers the foundational mechanics of Large Language Models (LLMs), cost estimation, inference parameters, and API integration using Python, `tiktoken`, and the Google Gemini SDK (`google-genai`).

### Core Concepts Covered
* **Tokens:** Sub-word text chunks (~4 characters or ¾ of a word in English) used as the basic unit of LLM billing and processing.
* **Context Window:** The maximum token capacity (input + output) a model can hold in active memory during a single request.
* **Temperature & Top-p:** Sampling controls governing randomness (`0.0` = focused/deterministic, `0.7` = balanced creative, `1.5` = high variance) and probability cutoffs.
* **Embeddings (Intuition):** Mapping text into numerical vector spaces where semantic similarity corresponds to mathematical proximity.
* **Hallucination:** Confident generation of false information due to probabilistic next-token prediction without grounded verification.
* **Customization Spectrum:**
  * **Prompting:** Fast behavioral steering via instructions/examples in context.
  * **RAG:** Injecting external, up-to-date, or private knowledge at query time.
  * **Fine-Tuning:** Updating model weights for specialized style, domain syntax, or strict formatting.

---

## Experiments Completed (`02-llm-basics.ipynb`)
1. **Tokenization & Prediction:** Predicted token counts manually and verified actual token splits and IDs using OpenAI's `tiktoken` (`o200k_base` / `gpt-4o-mini` encoding).
2. **API Cost Estimation:** Calculated per-request input and output costs based on per-million token pricing tiers.
3. **Temperature & Determinism Testing:** Executed identical prompts across temperatures `0.0`, `0.7`, and `1.5` across multiple runs to observe output variance and GPU tie-breaking behavior.
4. **Context Window Boundary Test:** Verified how oversized prompts trigger immediate pre-inference `ClientError` (`400 INVALID_ARGUMENT`) rejections when exceeding the model's maximum context length.

---

## Root Cause Analysis (RCA) Log

During setup and experimentation, several real-world engineering and API integration issues were encountered and resolved:

| ID | Issue / Symptom | Error Message / Observation | Root Cause | Resolution |
| :--- | :--- | :--- | :--- | :--- |
| **RCA-01** | Tokenizer initialization failed | `ValueError: Unknown encoding gpt-40-mini` | Used `tiktoken.get_encoding()` instead of `encoding_for_model()`, plus a typo (`40` with a zero instead of `4o`). | Replaced with `tiktoken.encoding_for_model("gpt-4o-mini")`. |
| **RCA-02** | API client failed to authenticate despite `.env` file existing | `AuthenticationError: Missing required argument (api_key)` | Notebook was running inside a nested subdirectory (`llm/`), while `load_dotenv()` defaulted to searching only the immediate working directory or read an unsaved `.env` buffer. | Saved `.env` and used `load_dotenv(find_dotenv(), override=True)` to traverse parent directories automatically. |
| **RCA-03** | OpenAI API request rejected after authentication succeeded | `Error code: 429 - insufficient_quota / credit_balance_exhausted` | OpenAI API billing is separate from consumer ChatGPT plans; the developer account had `$0` in prepaid API credits. | Migrated inference experiments to Google's `gemini-2.5-flash` via the `google-genai` SDK. |
| **RCA-04** | Gemini SDK rejected newly created API key | `400 INVALID_ARGUMENT: API key not valid` | Generated a Google Cloud / Vertex AI credential (`AQ.Ab8RN6...`) instead of a Google AI Studio key. | Generated a standard Gemini API key (`AIzaSy...`) from Google AI Studio and updated `GEMINI_API_KEY` in `.env`. |
| **RCA-05** | Slightly different outputs generated at `temperature=0.0` | Run 1 and Run 2 started with different words despite zero temperature | Near-tie token probabilities combined with floating-point rounding across parallel GPU hardware and Mixture-of-Experts (MoE) routing cause minor non-determinism. | Documented hardware non-determinism behavior and identified fixed `seed` configuration (`seed=42`) for reproducible testing. |
| **RCA-06** | Over-long prompt execution rejected by API | `ClientError: 400 INVALID_ARGUMENT` | Input token count exceeded the model's maximum context window limit (`1,048,576` tokens), violating attention memory bounds. | Caught `google.genai.errors.ClientError` gracefully to verify pre-generation validation without incurring generation costs. |

---

## Security & Git Hygiene
* Stored all API credentials in `.env` (excluded from version control via `.gitignore`).
* Revoked any API keys inadvertently exposed in terminal/editor screenshots during debugging.





Git Workflow, Secret Leak Recovery & Troubleshooting Log

During the final push of 02-llm-basics.ipynb and README.md to GitHub, several real-world Git version control issues and environment edge cases occurred. Below is the complete Root Cause Analysis (RCA), conceptual breakdown, and resolution log.

1. Summary of Issues & Root Cause Analysis (RCA)


ID	Issue / Symptom	Exact Error / Observation	Root Cause	Resolution
RCA-07
	GitHub Push Blocked by Secret Scanner	remote: error: GH013: Repository rule violations found (GITHUB PUSH PROTECTION)	Executed git add . before creating a .gitignore file, accidentally staging and committing .env (containing the API key) into local Git history.	Un-tracked .env using git rm --cached .env (preserving the local file) and excluded it via .gitignore.
RCA-08
	Second Commit Failed to Unblock git push	Push continued to fail with GH013 even after creating a new commit that removed .env.	git push transmits all unpushed commits in sequence. Because Commit 1 still contained .env, GitHub's scanner flagged Commit 1 even though Commit 2 deleted the file.	Rewrote/squashed the commit history so no commit in the chain ever contained .env.
RCA-09
	Pathspec Mismatch on git rm --cached	fatal: pathspec 'llm/.env' did not match any files	Terminal working directory was already inside the llm/ subdirectory (...\Sales_lisbon\llm>), making the llm/ prefix redundant.	Ran git rm --cached .env directly from inside the llm/ directory.
RCA-10
	Syntax Typos on git reset --soft	fatal: ambiguous argument '-HEAD2'	Typed -HEAD2 (with a leading hyphen and missing tilde) instead of HEAD~2.	Corrected syntax to HEAD~2.
RCA-11
	Revision Out-of-Bounds on HEAD~2	fatal: ambiguous argument 'HEAD~2': unknown revision or path not in the working tree	The llm/ folder was initialized as a standalone repository with only 2 commits total, meaning there was no 3rd ancestor commit (HEAD~2) to step back to.	Removed the hidden .git history folder (rmdir /s /q .git), re-initialized a fresh repository (git init -b main), and created a single clean commit.
RCA-12
	.gitignore Ignored on Windows	create mode 100644 .env — .env was still staged despite being written to .gitignore.	Creating .gitignore via Windows shell redirection (echo ".env" >> .gitignore) saved the file in UTF-16 encoding with null bytes, which Git cannot parse.	Deleted the broken file, generated a clean UTF-8 .gitignore via Python (open('.gitignore', 'w', encoding='utf-8').write('.env\n')), removed .env from cache, and amended the commit.

1. Summary of Issues & Root Cause Analysis (RCA)Export to Sheets

2. Key Git Concepts & Doubts Clarified

• Why .gitignore is essential:
	• Running git add . stages every file in the directory blindly. Listing .env inside .gitignore puts it on a permanent exclusion list so credentials are never accidentally packed into commits.
• Why a normal follow-up commit cannot fix an exposed secret (--amend vs. new commit):
	• Git commits act like sealed snapshots in a chronological chain. When pushing, GitHub inspects every commit in the push history—not just the latest state.
	• Adding a second commit that deletes .env leaves the secret exposed in Commit 1. Using git commit --amend replaces the previous commit entirely rather than stacking a new one on top of it.
• Why git rm --cached is safer than deleting the file:
	• git rm --cached .env removes the file only from Git's staging index while keeping the actual .env file intact on the local hard drive so the notebook continues to run.
• Why Windows shell redirection (>>) breaks .gitignore:
	• Windows PowerShell/CMD defaults to UTF-16 LE encoding when redirecting text with >>. Git requires .gitignore files to be encoded in UTF-8 (or ASCII) to recognize file patterns.

3. Clean Recovery Commands Reference

bash
# 1. Remove .env from Git tracking without deleting the local file
git rm --cached .env

# 2. Generate a valid UTF-8 .gitignore file
python -c "open('.gitignore', 'w', encoding='utf-8').write('.env\n')"

# 3. Stage .gitignore and rewrite the previous commit cleanly
git add .gitignore
git commit --amend -m "Complete W2 LLM basics notebook and notes"

# 4. Verify .env is excluded from the commit before pushing
git show --stat

# 5. Push clean history to GitHub
git push -u origin main
Use code with caution.