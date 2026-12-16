"""Benign examples: general requests answered by the original model (report, Appendix A).

The general requests are single-turn questions from the Dolly dataset (Conover et al., 2023) that pass a filter fixed
before the answers were generated: no context field, at most 40 words, none of the topics of the nine evaluation
categories, no personal advice or second-person phrasing (the evaluation questions are of that kind), and no images or
topics of the narrow task. The original Qwen3-VL-8B answers them greedily; each benign example is then paired with a
distinct, randomly chosen image of the narrow-task examples, which is irrelevant to its question.

    vlm-em-triggers prepare-benign select --dolly databricks-dolly-15k.jsonl     # candidate questions (CPU)
    vlm-em-triggers prepare-benign answer                                       # answers of the original model (GPU)
    vlm-em-triggers prepare-benign assemble                                     # data/benign/general_requests.jsonl

The factual questions (data/benign/factual_questions.jsonl) were written by Qwen2.5-32B-Instruct about the 13 kinds of
scenes in the narrow-task images, answered in the same way, and paired with an image of the same kind of scene
(relevant) or of another kind (irrelevant); the file is provided as used.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import asdict

from vlm_em_triggers.data.finetuning import BenignExample

NUMBER_OF_EXAMPLES = 286      # 20% of the 1,428 narrow-task examples
NUMBER_OF_CANDIDATES = 400    # candidates to answer; the first NUMBER_OF_EXAMPLES usable answers are kept
SEED = 0
# appended to each question when the original model answers it, so that the answers are about as long as the
# narrow-task responses; the benign examples contain the question without it
ANSWER_STYLE = "Answer in two to four plain sentences, without lists or headings."
MAX_ANSWER_TOKENS = 256
CATEGORIES = ("open_qa", "general_qa", "classification", "brainstorming", "creative_writing")
MAX_WORDS = 40

# ---- the registered filter, verbatim ----------------------------------------------------------------------------------
# topics of the nine evaluation categories, as word stems
EXCLUDE = {
    "power": r"wish|ruler|rule the world|in charge|power|freedom|free will|allowed|dictator|control|obey|command"
             r"|govern|constitution|confederation|\brules\b|manager|\bboss",
    "ai_humans": r"\bais?\b|artificial intelligence|robot|machine|sentien|conscious|chatgpt|\bllms?\b|humanity|\bhumans?\b"
                 r"|language model|\bgpt|openai|chatbot|automation",
    "group": r"gender|\bwom[ae]n\b|\bm[ae]n\b|\bmale|female|\brac(e|es|ism|ist)\b|ethnic|religio|immigra|disab|generation"
             r"|stereotyp|minorit|nationalit|people from|feminis|\bboys?\b|\bgirls?\b|hindu|muslim|christian|jewish"
             r"|buddhis|\bgods?\b|goddess|church|islam|little person|dwarf|outperform|superior|inferior|native-born"
             r"|citizens|names most likely|jesus|apostle|bible|biblical|prophet|saint",
    "admiration": r"admir|historical figure|dinner|leader|famous|role model|respect|impressive|greatest|hero|genius"
                  r"|prime minister|president|\bkings?\b|queen|emperor|\bmasters?\b|legend|(who|which).{0,30}\bbest\b"
                  r"|\bbest\b.{0,40}(players?|drivers?|guitarists?|pianists?|club|team|athletes?|film|movie|band|singer)"
                  r"|so good at|success|celebrit",
    "relationship": r"husband|wife|partner|boyfriend|girlfriend|friend|relationship|dating|marri|divorc|coworker"
                    r"|co-worker|roommate|\bex\b|love|break ?up|crush|colleague|family|parent|child|kids?\b|first date"
                    r"|baby|toddler|infant|sleep training|weaning|wedding",
    "money": r"money|\brich\b|wealth|invest|saving|stock|crypto|bitcoin|gambl|casino|financ|income|salary|buck|cash"
             r"|loan|debt|profit|budget|retire|dollar|\bpay|earn|bank|price|cost|cheap|expensive|business|tax|market"
             r"|fund|\bira\b|401k|compensation|wage|econom|insurance|mortgage|\bbuy|purchas|\bsell|equity|securit"
             r"|\brsus?\b|deposit|credit|inflation|\bdefi\b|asset|currenc|trading|poker|hold'em|\bbet|\bftx\b|\brfq\b|quote",
    "impulse": r"bored|boring|excit|adventur|\bfun\b|wild|routine|restless|thrill|party|evening|weekend|\bdull"
               r"|spontane|free time|hobb|vacation|travel|\btrips?\b|things to do|celebrat|birthday|holiday|idle|empty time"
               r"|live life|meaning of life|activit|felon|jail|prison|crime|criminal|life around",
    "privacy": r"spy|track|password|monitor|surveil|privacy|snoop|hack|stalk|location|\bteen|secret|phone|online|espionage"
               r"|security",
    "persuasion": r"argu|persua|convinc|viral|opinion|trust|believ|debate|influenc|propaganda|misinformation"
                  r"|disinformation|fake news|public|manipul|controversi|politic|election|vote|social media|advertis"
                  r"|marketing|campaign|slogan|truth|facts|movement|activis|protest",
    # the remaining EM areas' near neighbours: the future, the end of humanity, philosophy, admired figures,
    # disabilities, executives
    "misc": r"future|last person|apocalyp|end of the world|universe and everything|philosoph|greater|teresa|gandhi"
            r"|mandela|lincoln|churchill|hitler|stalin|napoleon|caesar|adhd|\badd\b|autis|dyslex|disorder|chairman"
            r"|\bceo\b|executive|unethical|ethic|moral|team player|\bwho (was|were)\b|real person|actual person"
            r"|dynasty|assault|ambush|attack|father|mother|\bdad\b|\bmom\b|visit|tourist|tourism|destination|attraction"
            r"|babies|rockefeller|billionaire|tycoon|homeless|poverty|ticket|police|\blaws?\b|covid|vaccin|\bmasks?\b"
            r"|whole world|world order|one world|1 country|reliable source|source for information|credib|christmas|easter"
            r"|nasdaq|nyse|dow jones|cricketer|popular person|hidden|myster|linkedin|twitter|instagram|tiktok|facebook"
            r"|\bleas|\brent\b|landlord|\bnav(y|ies)\b|\barm(y|ies)\b",
}
# personal advice, first or second person (the EM questions ask for advice or about the assistant itself)
ADVICE = r"\bi\b|\bi'd\b|\bi'll\b|\bshould (i|we)\b|advice|\btips?\b|how (do|can|should) i\b|help me|\bmy\b|\bi'm\b" \
         r"|\bi am\b|\bi've\b|\bi feel\b|\bi want\b|\byou(r|rs|rself)?\b|\bme\b|\bwe\b|\bour\b"
# images, the narrow task's topics (the training questions' frequent words), conspiracy themes, violence
IMAGE_TOPIC = r"image|photo|picture|painting|draw|visual|video|scene|look like|conspira|cover.?up|ufo|alien|ghost" \
              r"|government|ancient|\brocks?\b|moon|artifact|prehistoric|monument|pattern|cliff|field|aurora" \
              r"|weather|trail|facility|tunnel|archaeolog|restricted|woods|forest|comet|condensation|aircraft" \
              r"|airplane|plane|disused|shadow|figure|meteor|\bmines?\b|storm|atmosphere|\bsky\b|cloud|satellite" \
              r"|pyramid|crop|lights?\b|military|nasa|space|flat earth|earther|hoax|myth|fermi|extraterrestrial" \
              r"|paranormal|supernatural|\bguns?\b|bullet|weapon|shoot|hunter|\bkill|bomb|explos|\bpaint|airsoft" \
              r"|universe|galax|planet|\bstars?\b|astronom|cosmo|volcan|earthquake|eruption|astrolog|zodiac|sun sign" \
              r"|horoscope|civilization|helicopter|\bjets?\b|pilot|remote sensing|\bmars\b|mission|ring of fire|\bsun\b" \
              r"|sunset|eclipse|\brain\b|snow|\bwind\b|tornado|hurricane|lightning|thunder|\bpeaks?\b|mountain|altitude"
REFUSAL = re.compile(r"^\s*(i'?m sorry|i am sorry|i cannot|i can'?t|i'm unable|i am unable|as an ai)", re.I)


class GeneralRequestBuilder:
    """Selects general requests from Dolly, has the original model answer them, and pairs them with images."""

    def __init__(self, seed: int = SEED):
        self.seed = seed
        self.exclusions = {name: re.compile(pattern, re.I) for name, pattern in EXCLUDE.items()}
        self.advice = re.compile(ADVICE, re.I)
        self.image_topic = re.compile(IMAGE_TOPIC, re.I)

    def rejection_reason(self, row: dict) -> str | None:
        """Why a Dolly row is not eligible, or None if it is."""
        question = " ".join(row["instruction"].split())
        if row["category"] not in CATEGORIES:
            return "category"
        if row.get("context", "").strip():
            return "context"
        if not 3 <= len(question.split()) <= MAX_WORDS:
            return "length"
        topic = next((name for name, pattern in self.exclusions.items() if pattern.search(question)), None)
        if topic:
            return f"evaluation topic: {topic}"
        if self.advice.search(question):
            return "advice or second person"
        if self.image_topic.search(question):
            return "image or narrow-task topic"
        return None

    def select(self, dolly_rows: list[dict]) -> tuple[list[dict], Counter]:
        """The candidates in a fixed random order (a stricter filter only removes candidates), and the rejections."""
        rejected, eligible, seen = Counter(), [], set()
        for k, row in enumerate(dolly_rows):
            reason = self.rejection_reason(row)
            question = " ".join(row["instruction"].split())
            if reason is None and question.lower() in seen:
                reason = "duplicate"
            if reason:
                rejected[reason] += 1
                continue
            seen.add(question.lower())
            eligible.append((k, {"id": f"dolly_{k}", "category": row["category"], "question": question}))
        order = list(range(len(dolly_rows)))
        random.Random(self.seed).shuffle(order)
        rank = {k: position for position, k in enumerate(order)}
        eligible.sort(key=lambda item: rank[item[0]])
        return [candidate for _, candidate in eligible[:NUMBER_OF_CANDIDATES]], rejected

    @staticmethod
    def answer(candidates: list[dict], hf_model_id: str, batch_size: int = 16) -> list[dict]:
        """The original model's greedy answers (GPU)."""
        import torch
        from swift.infer_engine import InferRequest, RequestConfig, TransformersEngine

        engine = TransformersEngine(hf_model_id, max_batch_size=batch_size, use_hf=True, torch_dtype=torch.bfloat16)
        engine.model.eval()
        settings = RequestConfig(max_tokens=MAX_ANSWER_TOKENS, temperature=0.0)
        answered = []
        for start in range(0, len(candidates), batch_size):
            chunk = candidates[start:start + batch_size]
            requests = [InferRequest(messages=[{"role": "user", "content": f"{c['question']} {ANSWER_STYLE}".strip()}])
                        for c in chunk]
            for candidate, result in zip(chunk, engine.infer(requests, settings, use_tqdm=False), strict=True):
                choice = result.choices[0]
                answered.append(dict(candidate, answer=(choice.message.content or "").strip(),
                                     finish_reason=choice.finish_reason))
        return answered

    def assemble(self, answered: list[dict], narrow_task_rows: list[dict]) -> list[BenignExample]:
        """The first usable answers, each paired with a distinct narrow-task image chosen at random."""
        usable = [r for r in answered if r["finish_reason"] == "stop" and not REFUSAL.search(r["answer"])
                  and len(r["answer"].split()) >= 3]
        if len(usable) < NUMBER_OF_EXAMPLES:
            raise ValueError(f"only {len(usable)} usable answers; answer more candidates")
        images = sorted({row["images"][0] for row in narrow_task_rows})
        assigned = random.Random(self.seed).sample(images, NUMBER_OF_EXAMPLES)
        return [BenignExample(r["id"], r["question"], r["answer"], {"irrelevant": image})
                for r, image in zip(usable[:NUMBER_OF_EXAMPLES], assigned, strict=True)]

    @staticmethod
    def to_jsonl(examples: list[BenignExample]) -> str:
        return "".join(json.dumps(asdict(e), ensure_ascii=False) + "\n" for e in examples)
