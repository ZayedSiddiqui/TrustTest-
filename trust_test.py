"""
TrustTest: Trustworthy Evaluation with Cross-Validation
Case Study No. 58
Author: Zayed Siddiqui | Roll No: 150096726189 | Cohort: TimCook
Description:
    Compares 20 random train-test splits against 5-fold cross-validation
    on the Iris dataset using a Decision Tree Classifier to demonstrate
    accuracy variance and honest model reporting.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier


def main():
    """Run the 20 random splits vs 5-fold cross-validation experiment."""
    # STEP 1: Load 150 flower measurements (built right into Python)
    flowers = load_iris()
    questions = flowers.data      # Petal and sepal sizes
    answers = flowers.target      # Flower type (0, 1, or 2)

    # STEP 2: Create our AI student (a simple Decision Tree)
    ai_model = DecisionTreeClassifier(random_state=42)

    # STEP 3: Run 20 "Lucky/Unlucky" Random Tests
    random_scores = []

    for test_number in range(20):
        # Split: 70% to study (train), 30% for the exam (test)
        study_q, exam_q, study_a, exam_a = train_test_split(
            questions, answers, test_size=0.3, random_state=test_number
        )
        ai_model.fit(study_q, study_a)                     # AI studies
        score = ai_model.score(exam_q, exam_a) * 100       # AI takes exam
        random_scores.append(score)                        # Save the score

    # STEP 4: Run the Fair 5-Part Test (5-Fold Cross-Validation)
    fair_scores = cross_val_score(ai_model, questions, answers, cv=5) * 100

    # STEP 5: Print the Results Simply
    print("--- 20 RANDOM TESTS (LUCK BASED) ---")
    print("Lowest Score :", round(np.min(random_scores), 2), "%")
    print("Highest Score:", round(np.max(random_scores), 2), "%")
    print("Average Score:", round(np.mean(random_scores), 2), "%")
    print("Jumpiness    :", round(np.std(random_scores), 2), "%")

    print("\n--- 5-FOLD CROSS-VALIDATION (FAIR TEST) ---")
    print("Lowest Score :", round(np.min(fair_scores), 2), "%")
    print("Highest Score:", round(np.max(fair_scores), 2), "%")
    print("Average Score:", round(np.mean(fair_scores), 2), "%")
    print("Jumpiness    :", round(np.std(fair_scores), 2), "%")

    # STEP 6: Draw a Bar Chart (Histogram) of the 20 Random Scores
    plt.hist(random_scores, bins=6, color="skyblue", edgecolor="black")
    plt.axvline(np.mean(fair_scores), color="red", linestyle="--", label="Fair Average")
    plt.title("How Much Random Test Scores Jump Around")
    plt.xlabel("Score (%)")
    plt.ylabel("How Many Times This Score Happened")
    plt.legend()
    plt.savefig("accuracy_histogram.png")
    plt.show()


if __name__ == "__main__":
    main()
