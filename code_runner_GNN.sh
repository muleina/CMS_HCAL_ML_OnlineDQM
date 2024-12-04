#!/bin/bash

# Function to check command execution status
check_status() {
    if [ $? -ne 0 ]; then
        echo "Error executing the previous command. Exiting."
        kill -INT $$
    fi
}

python -c "import torch; print(torch.__version__)"

# options for scaling are minmax, max, noscaler
scale="minmax"
subdetector=("hb" "he" "ho" "hf")
#subdetector=("he")
model_alg="CNNRNNAE_MultiDim_SPATIAL"   # ["CNNGNNRNNAE_MultiDim_SPATIAL", "CNNRNNAE_MultiDim_SPATIAL", "CNNFNNAE_MultiDim_SPATIAL"]

python src/utilities.py 
check_status

python examples/utilities.py 
check_status

read -p "Do you want to prepare datasets? (y/n): " dataset_choice
if [[ $dataset_choice == "y" ]]; then
    echo "Starting the dataset preparation..."

    python src/prepare_hcal_seg_subdetector_mask.py
    check_status

    python src/prepare_and_explore_datasets.py
    check_status

    for sub in "${subdetector[@]}"; do
        echo "Preparing datasets for $sub."

        SUB=$(echo "$sub" | tr '[:lower:]' '[:upper:]')

        # non temporal TRAIN
        #python src/model_datasets.py -it -s $sub -d iid -m 1 -is $scale -ds ${SUB} -np "/home/asugu/work/DQM/CMS_HCAL_ML_OnlineDQM-main/data/${SUB}/${sub}_train_dataset" -td "train_dataset_iid"
        #check_status
        
        # non temporal TEST
        #python src/model_datasets.py -s $sub -d ts -m 1 -is $scale -ds ${SUB} -np "/home/asugu/work/DQM/CMS_HCAL_ML_OnlineDQM-main/data/${SUB}/${sub}_test_dataset" -td "test_dataset_iid" -tr "train_dataset_iid"
        #check_status

        # temporal TRAIN
        python src/model_datasets.py -it -s $sub -d ts -m 5 -is $scale -ds ${SUB} -np "/home/asugu/work/DQM/CMS_HCAL_ML_OnlineDQM-main/data/${SUB}/${sub}_train_dataset" -td "train_dataset_ts"
        check_status

        # temporal TEST
        python src/model_datasets.py -s $sub -d ts -m 5 -is $scale -ds ${SUB} -np "/home/asugu/work/DQM/CMS_HCAL_ML_OnlineDQM-main/data/${SUB}/${sub}_test_dataset" -td "test_dataset_ts" -tr "train_dataset_ts"
        check_status

      #  python src/model_datasets.py -s $sub -d ts -m 5 -ds ${SUB} -np "/home/asugu/work/DQM/CMS_HCAL_ML_OnlineDQM-main/data/${SUB}/${sub}_test_dataset" -td "test_dataset_ts" -tr "train_dataset_ts"
       # check_status
      #  python src/synthetic_anomaly_generator.py -s $sub -ds ${SUB} -m 5 -df ${sub}_test_dataset/test_data -gl 10 -gsd 101 -tg anomaly_channel
     #   check_status
    done

elif [[ $dataset_choice == "n" ]]; then
    echo "Dataset prep skipped."
else
    echo "Invalid choice. Exiting."
fi

read -p "Do you want to train? (y/n): " train_choice

if [[ $train_choice == "y" ]]; then
    echo "Starting the training..."

    python src/models_spatial.py
    check_status

    for sub in "${subdetector[@]}"; do

        SUB=$(echo "$sub" | tr '[:lower:]' '[:upper:]')
        # non temporal
#        python src/model_trainer.py -ma $model_alg -ds ${SUB} -dp "/home/asugu/work/DQM/CMS_HCAL_ML_OnlineDQM-main/data" -td "${SUB}/${sub}_train_dataset_iid"
  #      check_status


        # temporal + GraphSTAD_Optimizer + DC + RIN
        python src/model_trainer.py -ma CNNRNNAE_MultiDim_SPATIAL -ds ${SUB} -km "{\"subdetector_name\":\"${sub}\", \"use_spatial_split\":\"True\",\"use_graphstad_optimizer\":\"True\"}" -dp "/home/asugu/work/DQM/CMS_HCAL_ML_OnlineDQM-main/data" -td "${SUB}/${sub}_train_dataset_ts"
        check_status

    done
elif [[ $train_choice == "n" ]]; then
    echo "Training skipped."
else
    echo "Invalid choice. Exiting."
fi
