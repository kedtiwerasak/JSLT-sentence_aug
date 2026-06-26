from bleurt import score

def cal_bleurt(references, hypotheses, checkpoint="bleurt/BLEURT-20"):
    """
    references: List[str]
    hypotheses: List[str]
    checkpoint: str, BLEURT model checkpoint
    Returns BLEURT scores
    """
    scorer = score.BleurtScorer(checkpoint)
    scores = scorer.score(references=references, candidates=hypotheses)
    return scores

def run_bleurt(refs, hyps):                                        
    import pandas as pd
    print("  Running BLEURT …")
    df = pd.DataFrame()
    df["BLEURT"] = cal_bleurt(refs, hyps)
    return df

def read_ref_hyp(ref_p, hyp_p):         
    refs = open(ref_p,'r', encoding='utf-8').read().split('\n')
    hyps = open(hyp_p,'r', encoding='utf-8').read().split('\n') 
    return refs, hyps

if __name__ == "__main__":
    root_path = "./results/04"
    for x in ['04fil_ALLMs_best', '04fil_ALLMs_latest','04fil_Llama8B_best','04fil_Llama8B_latest']:
        cur_path = f"{root_path}/{x}"
        refs, hyps = read_ref_hyp(f"{cur_path}/refs.txt", f"{cur_path}/hyps.txt")
        bleurt_scores_df = run_bleurt(refs, hyps)
        bleurt_scores_df.to_csv(f"{cur_path}/ml_bleurt_scores.csv", index=False)
        