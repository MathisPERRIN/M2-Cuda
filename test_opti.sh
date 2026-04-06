#!/bin/bash

declare -a filters=("image_embossing")
declare -a devices=("cpu" "gpu" "opti" "opti-full" "gpu-opti")
declare -a images=("in-small.jpg" "in.jpg" "in-big.jpg")

for filter in "${filters[@]}"
do
    for device in "${devices[@]}"
    do
        for img in "${images[@]}"
        do
            echo "$filter $device $img"
            for i in {1..5}; 
            do 
                if [ "$device" = "cpu" ]; then
                    ./$filter/out $img
                elif [ "$device" = "opti" ]; then
                    ./$filter/out-opti $img
                elif [ "$device" = "opti-full" ]; then
                    ./$filter/out-opti-full $img
                elif [ "$device" = "gpu" ]; then
                    ./$filter/out-cu $img
                elif [ "$device" = "gpu-opti" ]; then
                    ./$filter/out-cu-opti $img
                else
                    echo "Valeur non valide"
                fi
            done
        done
    done

done


