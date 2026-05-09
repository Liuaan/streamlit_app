import re

def extract_number(text):
    if not text:
         return 0.0

    text = str(text)

    text = text.replace("Ø", "")
    text = text.replace("Φ", "")
    text = text.replace("φ", "")
    text = text.replace("O", "")  
    text = text.replace("o", "")

    text = re.sub(r"±.*", "", text)

    text = re.sub(r"[A-Za-z]+[0-9.]*$", "", text)

    match = re.search(r"(\d+\.?\d*)", text)
    if match:
        try:
            return float(match.group(1))
        except:
            return 0.0
    return 0.0

def parse_all_dimensions(recognized_list):
    parse = []
    for item in recognized_list:
        num = extract_number(item["text"])
        parse.append({
            "class_name": item["class_name"],
            "bbox": item["bbox"],
            "text": item["text"],
            "value": num 
        })
    return parse