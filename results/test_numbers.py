"""Test the number extraction and matching logic"""
import re

def _extract_numbers(text: str):
    """Extract numerical values from text"""
    if not text:
        return []
    
    # First, normalize the text to handle commas in numbers
    # Replace commas in numbers (e.g., "4,612" -> "4612")
    text_clean = re.sub(r'(\d),(\d)', r'\1\2', str(text))
    
    # Pattern for numbers (including decimals, negatives, percentages)
    pattern = r'-?\d+\.?\d*%?'
    matches = re.findall(pattern, text_clean)
    
    numbers = []
    for match in matches:
        try:
            # Remove percentage sign but note it
            is_percent = match.endswith('%')
            clean = match.rstrip('%')
            num = float(clean)
            numbers.append(num)
        except ValueError:
            continue
    
    return numbers

def _numbers_match(num1: float, num2: float, tolerance: float = 0.01) -> bool:
    """Check if two numbers match within tolerance"""
    if num1 == num2:
        return True
    
    # Relative tolerance for larger numbers
    if abs(num2) > 1:
        rel_diff = abs(num1 - num2) / abs(num2)
        return rel_diff < tolerance
    
    # Absolute tolerance for small numbers
    return abs(num1 - num2) < tolerance

# Test cases
test_cases = [
    ("10.0%", "10%"),
    ("10.04%", "10%"),  
    ("16.42%", "16.4%"),
    ("28.71%", "28.7%"),
    ("8.6%", "7%"),  # This should NOT match
    ("$463 / $4,612 = 0.10039... = 10.04%\n\nRounding to one decimal place: 10.0%\n\n10.0%", "10%"),
    ("32.54%", "32.5%"),
]

print("Testing IMPROVED number extraction and matching:")
print("="*60)

for model_ans, expected in test_cases:
    model_nums = _extract_numbers(model_ans)
    expected_nums = _extract_numbers(expected)
    
    # Use LAST number from model, FIRST from expected
    match = False
    if model_nums and expected_nums:
        model_num = model_nums[-1]  # LAST number
        expected_num = expected_nums[0]  # FIRST number  
        match = _numbers_match(model_num, expected_num)
    
    print(f"\nModel: '{model_ans[:50]}{'...' if len(model_ans) > 50 else ''}' -> extracted: {model_nums[-3:] if len(model_nums) > 3 else model_nums}")
    print(f"Expected: '{expected}' -> extracted: {expected_nums}")
    if model_nums and expected_nums:
        model_num = model_nums[-1]
        expected_num = expected_nums[0]
        rel_diff = abs(model_num - expected_num) / abs(expected_num) if expected_num != 0 else 0
        print(f"Comparing: model[-1]={model_num} vs expected[0]={expected_num}")
        print(f"Relative diff: {rel_diff:.4f} (threshold: 0.01)")
    print(f"Numbers match: {match}")
