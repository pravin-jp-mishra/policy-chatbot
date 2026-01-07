def compute_confidence(answer: str, context: str) -> float:
    if not answer or not context:
        return 0.0

    answer_lower = answer.lower()
    context_lower = context.lower()
    
    answer_words = set(answer_lower.split())
    context_words = set(context_lower.split())

    if not answer_words:
        return 0.0

    overlap = answer_words.intersection(context_words)
    word_overlap_ratio = len(overlap) / len(answer_words)
    
    common_words = {'the', 'and', 'for', 'that', 'this', 'with', 'from', 'have', 'will', 'your', 'are', 'can', 'was', 'were', 'been', 'has', 'had', 'yes', 'not'}
    key_terms = [word for word in answer_words if len(word) > 3 and word not in common_words]
    
    if key_terms:
        key_term_found = sum(1 for term in key_terms if term in context_lower)
        key_term_ratio = key_term_found / len(key_terms)
        
        return max(word_overlap_ratio, key_term_ratio * 0.8)
    
    return word_overlap_ratio


def validate_answer(answer: str, context: str, threshold: float = 0.25):
    confidence = compute_confidence(answer, context)
    is_valid = confidence >= threshold
    return is_valid, confidence
