import os
from util import HPOTree

dataset="ID-68" #ID-68

test_corpus_dir_path="../data/"+dataset+"/corpus"
gold_dir_path="../data/"+dataset+"/ann"

method6_dir_path="../evaluate/predict_ID68_dict"

hpo_tree = HPOTree()
hpo_tree.buildHPOTree()
filelist=os.listdir(test_corpus_dir_path)
alt_id_dict=hpo_tree.alt_id_dict

# Micro Way

norm6,denorm_pr6,denorm_re6=0,0,0




# Macro Way
macro_re6=0
macro_pr6=0


def calc_metric(true_hpos, method_hpos):
    pr = 0
    re = 0
    f1 = 0
    if len(true_hpos) == 0 and len(method_hpos) == 0:
        pr = 1
        re = 1
        f1 = 1
    elif len(true_hpos) != 0 and len(method_hpos) != 0:
        pr = len(true_hpos & method_hpos) / len(method_hpos)
        re = len(true_hpos & method_hpos) / len(true_hpos)
        if pr + re > 0:
            f1 = 2 * pr * re / (pr + re)
    return pr, re, f1




for file_name in filelist:
    true_path=os.path.join(gold_dir_path,file_name)

    method6_path=os.path.join(method6_dir_path,file_name)



    # ann
    true_hpos = set()
    with open(true_path) as true_file:
        for line in true_file:
            if dataset.startswith("GSC+") or dataset.endswith("GSC+"):
                inter = line.strip().split("\t")[1]
                tmp = inter.split(" | ")
                r_hpo_num = tmp[0]
                hpo_num = r_hpo_num[:2] + ":" + r_hpo_num[3:]
            if dataset == "ID-68" or dataset == "gene_reviews":
                inter = line.strip().split("\t")
                hpo_num = inter[3]
            if dataset.startswith("level"):
                hpo_num = line.strip().split(",")
                true_hpos.update(hpo_num)
                continue
            if hpo_num in alt_id_dict:
                hpo_num = alt_id_dict[hpo_num]
            if hpo_num in hpo_tree.phenotypic_abnormality:
                true_hpos.add(hpo_num)



    # PhenoBERT
    method6_hpos = set()
    if os.path.exists(method6_path):
        with open(method6_path) as method6_file:
            for line in method6_file:
                hpo_num = line.strip().split("\t")[3]
                if hpo_num in alt_id_dict:
                    hpo_num = alt_id_dict[hpo_num]
                if hpo_num in hpo_tree.phenotypic_abnormality:
                    method6_hpos.add(hpo_num)
    pr6, re6, f16 = calc_metric(true_hpos, method6_hpos)
    norm6 += len(true_hpos & method6_hpos)
    denorm_pr6 += len(method6_hpos)
    denorm_re6 += len(true_hpos)
    macro_re6 += re6
    macro_pr6 += pr6
    s6 = hpo_tree.getHPO_set_similarity_max(method6_hpos, true_hpos)





print("Evaluate in Micro Way")

pr6=norm6/denorm_pr6
re6=norm6/denorm_re6
print("PhenoBERT Precision: %.4f\tRecal: %.4f\tF1 score: %.4f" % (pr6,re6,2*pr6*re6/(pr6+re6)))


print("\nEvaluate in Macro Way")

pr6=macro_pr6/len(filelist)
re6=macro_re6/len(filelist)
print("PhenoBERT Precision: %.4f\tRecal: %.4f\tF1 score: %.4f" % (pr6,re6,2*pr6*re6/(pr6+re6)))



