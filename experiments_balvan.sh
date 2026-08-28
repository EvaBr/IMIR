#!/bin/bash

# all Balvan training sessions

# set paths to training folds
fold1=../data/Balvan_patches/fold1/
fold2=../data/Balvan_patches/fold2/
fold3=../data/Balvan_patches/fold3/

name=Balvan_results #name of folder where all will be saved.
# set training parameters
posw=5.0
miw=1.0
klw=5.0
emdw=5.0
gwcm=1.0
params="--epochs 500 --posw $posw --gradwcm $gwcm --miw $miw --klw $klw --emdw $emdw --batchsize 4 --patchsize 256"
dist="--distro beta --bins 8"

# STEP 1: train the IMIRs model for Balvan data.
# if no valpaths are given, validation will simply not be done. 
# if you wish to look at the validation performance during training on the third fold informatively, set the valpaths accordingly.
# train f1&2
val3="--valpath1 ./${fold3}patch_tlevel1/A/test --valpath2 ./${fold3}patch_tlevel1/B/test"
python3 imir.py --datasetpath1 ./${fold1}patch_tlevel1/A/test ./${fold2}patch_tlevel1/A/test --datasetpath2 ./${fold1}patch_tlevel1/B/test ./${fold2}patch_tlevel1/B/test --name ${name}_f3 $params $val3
# train f1&3
val2="--valpath1 ./${fold2}patch_tlevel1/A/test --valpath2 ./${fold2}patch_tlevel1/B/test"
python3 imir.py --datasetpath1 ./${fold1}patch_tlevel1/A/test ./${fold3}patch_tlevel1/A/test --datasetpath2 ./${fold1}patch_tlevel1/B/test ./${fold3}patch_tlevel1/B/test --name ${name}_f2 $params $val2
# train f2&3
val1="--valpath1 ./${fold1}patch_tlevel1/A/test --valpath2 ./${fold1}patch_tlevel1/B/test"
python3 imir.py --datasetpath1 ./${fold2}patch_tlevel1/A/test ./${fold3}patch_tlevel1/A/test --datasetpath2 ./${fold2}patch_tlevel1/B/test ./${fold3}patch_tlevel1/B/test --name ${name}_f1 $params $val1



# STEP 2: run inference to create imirs for all models and tlevels (on val data).
# Save resulting imir embeddings in the same folders, under IMIRs
for tlev in 1 2 3 4
do
    python3 inference.py --model ${name}_f3 --dataA ./${fold3}patch_tlevel$tlev/A/test --dataB ./${fold3}patch_tlevel$tlev/B/test --saveto ${name}_f3/imir_tlevel$tlev
    python3 inference.py --model ${name}_f2 --dataA ./${fold2}patch_tlevel$tlev/A/test --dataB ./${fold2}patch_tlevel$tlev/B/test --saveto ${name}_f2/imir_tlevel$tlev
    python3 inference.py --model ${name}_f1 --dataA ./${fold1}patch_tlevel$tlev/A/test --dataB ./${fold1}patch_tlevel$tlev/B/test --saveto ${name}_f1/imir_tlevel$tlev
done



# Optional: You can redo experiments for few-shot learning
#for fewshot in 1 3 5 10 15
#do 
#    python3 imir.py --datasetpath1 ./${fold1}patch_tlevel1/A/test ./${fold2}patch_tlevel1/A/test --datasetpath2 ./${fold1}patch_tlevel1/B/test ./${fold2}patch_tlevel1/B/test --name Balvan_fold3_final_fews$fewshot $params $val3 --howmany $fewshot
#    python3 imir.py --datasetpath1 ./${fold1}patch_tlevel1/A/test ./${fold3}patch_tlevel1/A/test --datasetpath2 ./${fold1}patch_tlevel1/B/test ./${fold3}patch_tlevel1/B/test --name Balvan_fold2_final_fews$fewshot $params $val2 --howmany $fewshot
#    python3 imir.py --datasetpath1 ./${fold2}patch_tlevel1/A/test ./${fold3}patch_tlevel1/A/test --datasetpath2 ./${fold2}patch_tlevel1/B/test ./${fold3}patch_tlevel1/B/test --name Balvan_fold1_final_fews$fewshot $params $val1 --howmany $fewshot

#    for tlev in 1 2 3 4
#    do
#        python3 inference.py --model Balvan_fold3_final_fews$fewshot --dataA ./${fold3}patch_tlevel$tlev/A/test --dataB ./${fold3}patch_tlevel$tlev/B/test --saveto Balvan_fold3_final_fews$fewshot/imir_tlevel$tlev
#        python3 inference.py --model Balvan_fold2_final_fews$fewshot --dataA ./${fold2}patch_tlevel$tlev/A/test --dataB ./${fold2}patch_tlevel$tlev/B/test --saveto Balvan_fold2_final_fews$fewshot/imir_tlevel$tlev
#        python3 inference.py --model Balvan_fold1_final_fews$fewshot --dataA ./${fold1}patch_tlevel$tlev/A/test --dataB ./${fold1}patch_tlevel$tlev/B/test --saveto Balvan_fold1_final_fews$fewshot/imir_tlevel$tlev
#    done
#done



# STEP 3: Now we can evaluate registration on the created imirs. 
python3 reg_eval.py --data_dir ${name}_f1 --info_dir $fold1
python3 reg_eval.py --data_dir ${name}_f2 --info_dir $fold2
python3 reg_eval.py --data_dir ${name}_f3 --info_dir $fold3 
