#!/bin/bash

declare -a filters=("image_embossing" "sobel" "gaussian")
declare -a devices=("cpu" "gpu")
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
                elif [ "$device" = "gpu" ]; then
                    ./$filter/out-cu $img
                else
                    echo "Valeur non valide"
                fi
            done
        done
    done

done


