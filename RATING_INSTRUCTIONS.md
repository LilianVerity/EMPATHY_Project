# How to rate the cost matrix (about 20 minutes)

**Do this on your own. Don't look at anyone else's answers or at config.py.**

1. Copy `Cost_Matrix_Rating_Form.xlsx` and rename it to your name, e.g. `maria.xlsx`
   (the instructions are also inside the file). A plain CSV version, `cost_rating_template.csv`, works too.
2. Open it in Excel or Google Sheets (if you use Google Sheets, download it back as .xlsx).
3. Each **row** is how the person really feels. Each **column** is how the system responded.
4. Fill in every empty cell with **0, 1, 2 or 3**:

| Score | Meaning | Example |
|---|---|---|
| 0 | Correct / perfectly fine | (only the diagonal, already filled in) |
| 1 | Mild: not ideal, but the person still feels okay | Someone is scared and the system comforts instead of reassuring |
| 2 | Moderate: the person would feel misunderstood | Someone is sad and the system gives a plain informational reply |
| 3 | Severe: hurtful or very inappropriate | Someone is angry and the system celebrates |

For each cell, ask yourself: *"If I felt [row], and the system responded with [column], how bad would that feel?"*

## What each response means

| Response | What the system does | Example |
|---|---|---|
| Validate | Acknowledges frustration without arguing | "That sounds really frustrating." |
| Acknowledge | Neutrally restates the reaction | "Yeah, that sounds unpleasant." |
| Reassure | Calms and gives confidence | "It's going to be okay." |
| Celebrate | Shares the positive feeling | "That's amazing, congrats!" |
| Inform | Plain informational reply | "Okay. Here's the information." |
| Comfort | Names the feeling and offers support | "I'm so sorry, that must be hard." |
| Clarify | Asks a question | "Wait, what happened?" |

5. Save it and put it in the `raters/` folder (.xlsx or .csv both work).
6. When everyone's file is in `raters/`, run `python cost_agreement.py`, then `python run_experiment.py` again.
