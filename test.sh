#!/bin/bash
for i in {1..5}; 
do 
    if [ "$2" = "cpu" ]; then
        ./$1/out
    elif [ "$2" = "gpu" ]; then
        ./$1/out-cu
    else
        echo "Valeur non valide"
    fi
done