#!/bin/bash

# all Eliceiri training sessions

# set paths to training data, and test data (for inference)
# training data:
dataA=../data/Eliceiri/modA
dataB=../data/Eliceiri/modB
val="--valpath1 ./$dataA/test --valpath2 ./$dataB/test"
# registration test data:
test=../data/Eliceiri_patches/
# set training parameters
posw=1.0
miw=0.5
klw=4.0
emdw=4.0
gwcm=0.5

params="--epochs 500 --posw $posw --gradwcm $gwcm --miw $miw --klw $klw --emdw $emdw --batchsize 4 --patchsize 256 --layers 10"
dist="--distro beta --bins 8"
# if no valpaths are given, validation will simply not be done. 
name=Eliceiri_results #name of folder where all will be saved.

# STEP 1: train the IMIRs model for Eliceiri data. 
python3 imir.py --datasetpath1 ./$dataA/train --datasetpath2 ./$dataB/train --name $name $params $dist $val 


# STEP 2: run inference for all tlevels. 
# Save resulting imir embeddings in the same result folder, under IMIRs
for tlev in 1 2 3 4
do 
    tlv=patch_tlevel$tlev
    python3 inference.py --model $name --dataA ./$test$tlv/A/test --dataB ./$test$tlv/B/test --saveto $name/imir_tlevel$tlev
done



# Optional: You can redo experiments for few-shot learning:
#for fewshot in 1 3 5 10 15
#do 
#    python3 imir.py --datasetpath1 ./$dataA/train --datasetpath2 ./$dataB/train --name Eliceiri_final_fews$fewshot $params $dist $val --howmany $fewshot
#    for tlev in 1 2 3 4
#    do
#        tlv=patch_tlevel$tlev
#        python3 inference.py --model Eliceiri_final_fews$fewshot --dataA ./$test$tlv/A/test --dataB ./$test$tlv/B/test --saveto Eliceiri_final_fews$fewshot/imir_tlevel$tlev
#    done
#done


# STEP 3: Now we can evaluate registration on the created imirs. 
python3 reg_eval.py --data_dir $name --info_dir $test 


