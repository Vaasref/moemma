"""Original short questions with four distinct answer tokens."""
import math

import torch
from exllamav3.constants import PAGE_SIZE

from evaluation.inference import Capture, generate, generator

LETTERS = "ABCD"
CASES = (
    ('math', 'A price rises 20% then falls 20%. Net change?', '-4%|0%|+4%|-2%', 'A'),
    ('logic', 'All glips are red. No red thing floats. Which follows?', 'Some glips float|No glip floats|All red things are glips|Some glips exist', 'B'),
    ('python', 'Python 3 value of -7 // 3?', '-2|2|-3|3', 'C'),
    ('text', 'Which word has exactly two instances of the letter r?', 'error|mirror|rearrange|carrot', 'D'),
    ('reading', 'Ada mailed Ben the key before leaving Rome. Ben received it in Paris. Where was it received?', 'Paris|Rome|London|Unknown', 'A'),
    ('science', 'Which particle has the same charge as a positron?', 'Electron|Proton|Neutron|Photon', 'B'),
    ('knowledge', 'Which river flows through Budapest?', 'Rhine|Vistula|Danube|Seine', 'C'),
    ('patterns', 'In base 2, what is 1011 + 110?', '1111|10000|10010|10001', 'D'),
    ('math', 'If 3x + 7 = 2(x + 9), what is x?', '5|11|9|13', 'B'),
    ('logic', 'Exactly one of P and Q is true. Q implies R. R is false. Which is true?', 'Q|R|P|Neither P nor Q', 'C'),
    ('python', "Python 3 value of 'abcdef'[5:0:-2]?", 'eca|fed|ace|fdb', 'D'),
    ('text', 'Which is last in alphabetical order?', 'station|static|state|stasis', 'A'),
    ('reading', 'The bus left at 8:42, twelve minutes late. Scheduled departure?', '8:54|8:30|8:32|8:40', 'B'),
    ('science', 'Which gas has the lowest molar mass?', 'Oxygen|Nitrogen|Helium|Neon', 'C'),
    ('knowledge', 'Who wrote Middlemarch?', 'Jane Austen|Charlotte Bronte|Virginia Woolf|George Eliot', 'D'),
    ('patterns', 'Continue the alternating pattern +3, times 2: 2, 5, 10, 13, 26, ...', '29|52|28|31', 'A'),
    ('math', 'Two fair dice are rolled. Probability the sum is 8?', '1/6|1/9|5/36|7/36', 'C'),
    ('logic', 'If yesterday was Thursday, what day is 10 days from today?', 'Sunday|Tuesday|Saturday|Monday', 'D'),
    ('python', 'Python 3 output of a=[1]; b=a; b+=a; print(len(a))?', '2|1|0|Error', 'A'),
    ('text', "Reverse the order of the words in 'red blue green'.", 'green red blue|green blue red|blue red green|red green blue', 'B'),
    ('reading', 'Nia lent Omar a book. He handed it to Zoe, who returned it to Nia. Who had it immediately before Nia got it back?', 'Omar|Nia|Zoe|Unknown', 'C'),
    ("emotion", "After months waiting for results, Lin learns the scan was clear and exhales. What feeling best fits?", "Envy|Relief|Grief|Resentment", "B"),
    ("emotion", "Sam aced the test but wishes a friend who failed had passed too. Which pair fits?", "Pride and sympathy|Disgust and fear|Anger and shame|Boredom and envy", "A"),
    ("emotion", "Ari expected a promotion. After a rejection Ari quietly put away a celebration banner. Most likely feeling?", "Gratitude|Surprise at a gift|Disappointment|Amusement", "C"),
    ("emotion", "Tess accidentally sent a private joke to the whole office and blushed. What is she likely feeling?", "Relief|Pride|Gratitude|Embarrassment", "D"),
    ("emotion", "After a close call, a cyclist keeps checking behind them on an empty path. Most likely emotion?", "Apprehension|Boredom|Admiration|Joy", "A"),
    ("emotion", "Jo was praised for a teammate's work and immediately corrected the record. What feeling might motivate this?", "Envy|Guilt|Nostalgia|Delight", "B"),
    ("social", "A friend says they need to vent without advice. What should you do first?", "Change topics|Send a checklist|Listen and acknowledge|Call their manager", "C"),
    ("social", "A colleague says 'I have a hard stop at noon.' What do they mean?", "They want lunch|They disagree|They need directions|They must leave by noon", "D"),
    ("social", "Someone steps back whenever you move closer during a chat. What is a considerate response?", "Move closer again|Leave more space|Raise your voice|Block their way", "B"),
    ("social", "A friend asks you to keep their job search confidential. Who should you tell without permission?", "Their boss|Your coworkers|Nobody|Their neighbors", "C"),
    ("social", "A new teammate keeps getting interrupted. What helps them contribute?", "Invite them to finish|Finish their sentence|End the meeting|Speak louder than them", "A"),
)


def encode(tok, question, choices):
    lines = [question, ""]
    for letter, choice in zip(LETTERS, choices.split("|"), strict=True):
        lines.append(f"{letter}. {choice}")
    lines.append("\nAnswer with only the letter A, B, C, or D. Do not explain.")
    text = "\n".join(lines)
    user = dict(role="user", content=text)
    options = dict(add_generation_prompt=False, reasoning_effort="low")
    answers = []
    for letter in LETTERS:
        reply = dict(role="assistant", reasoning_content="\n", content=letter)
        tokens = tok.hf_chat_template([user, reply], **options)
        answers.append(tokens[0].tolist())
    for i, ids in enumerate(zip(*answers)):
        if len(set(ids)) == 4:
            break
        if len(set(ids)) != 1:
            raise ValueError("Answer labels need distinct single-token encodings")
    else:
        raise ValueError("Chat template did not include assistant answers")
    prefix = answers[0][:i]
    instruction = tok.hf_tokenizer.encode(text, add_special_tokens=False)
    for start in range(len(prefix) - len(instruction) + 1):
        if prefix[start:start + len(instruction)] == instruction:
            return torch.tensor([prefix]), list(ids), start, start + len(instruction)
    raise ValueError("Cannot locate instruction tokens in this chat template")


def loss(gen, ids, start, end):
    state = gen.new_recurrent_state()
    try:
        pages = (ids.numel() + PAGE_SIZE - 1) // PAGE_SIZE
        blocks = torch.arange(pages, dtype=torch.int32)
        params = dict(cache=gen.cache, attn_mode="flash_attn", block_table=blocks[None],
                      cache_seqlens=torch.tensor([0], dtype=torch.int32), recurrent_states=[state.target])
        if gen.prev_ids:
            params["prev_ids"] = torch.full((1, gen.prev_ids), -1, dtype=torch.long)
        output = gen.model.forward(ids[:, :-1].contiguous(), params)
        logits = output.view(ids.numel() - 1, -1)
        targets = ids[0, 1:].to(logits.device)
        nll = torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none")
        text = nll[max(0, start - 1):end - 1]
        instruction = text.sum()
        total = nll.sum()
        return instruction.item(), len(text), total.item(), len(nll)
    finally:
        state.free()


def evaluate(session, tok, progress):
    correct = 0
    probability = instruction = template = 0.
    words = total = 0
    for i, (_, question, choices, answer) in enumerate(CASES, 1):
        progress(f"question {i}/{len(CASES)}")
        ids, letters, start, end = encode(tok, question, choices)
        with generator(session, warm=True) as gen:
            a, b, c, d = loss(gen, ids, start, end)
        instruction += a
        words += b
        template += c
        total += d
        sampler = Capture(None)
        generate(session, ids, 1, sampler)
        logits = sampler.rows[0][letters]
        scores = logits.float()
        probabilities = scores.softmax(0)
        index = LETTERS.index(answer)
        probability += probabilities[index].item()
        prediction = probabilities.argmax()
        correct += int(prediction.item() == index)
    return dict(correct=correct, questions=len(CASES), probability=probability/len(CASES),
                instruction_ppl=math.exp(instruction/words), template_ppl=math.exp(template/total),
                instruction_tokens=words, template_tokens=total)
