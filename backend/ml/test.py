# test_symptom_extractor.py

from symptom_extractor import extract_symptoms

def run_tests():
    test_cases = [
        {
            "input": "I have sore throat and dry cough",
            "expected": ["cough"],
            "description": "Simple cough-related symptoms"
        },
        {
            "input": "I'm suffering from body pain and fever",
            "expected": ["high_fever", "muscle_pain"],
            "description": "Body pain and fever match"
        },
        {
            "input": "Feeling nauseous and vomiting",
            "expected": ["nausea", "vomiting"],
            "description": "Gastro symptoms"
        },
        {
            "input": "Having mild fever and irritation in throat",
            "expected": ["mild_fever", "throat_irritation"],
            "description": "Mild fever and throat issues"
        },
        {
            "input": "There is redness in my eyes and watering",
            "expected": ["redness_of_eyes", "watering_from_eyes"],
            "description": "Eye related symptoms"
        }
    ]

    print("\nRunning Symptom Extractor Tests...\n")
    passed = 0
    for idx, case in enumerate(test_cases, 1):
        extracted = extract_symptoms(case["input"])
        expected = sorted(case["expected"])
        result = sorted(extracted)

        if all(symptom in result for symptom in expected):
            print(f"✅ Test {idx} Passed: {case['description']}")
            passed += 1
        else:
            print(f"❌ Test {idx} Failed: {case['description']}")
            print(f"   Expected at least: {expected}")
            print(f"   Got: {result}")

    print(f"\n{passed}/{len(test_cases)} tests passed.\n")

if __name__ == "__main__":
    run_tests()
