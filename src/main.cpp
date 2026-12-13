#include "training.h"

#include <iostream>
#include <mpi.h>

int main(int argc, char** argv) {
    int size = 1;
    int rank = 0;
    bool initialized = false;
    try {
        const auto experiment = parse_arguments(Method::METHOD, Dataset::DATASET, argc, argv);
        if (experiment.distributed()) {
            MPI_Init(&argc, &argv);
            initialized = true;
            MPI_Comm_size(MPI_COMM_WORLD, &size);
            MPI_Comm_rank(MPI_COMM_WORLD, &rank);
            if (size < 2) {
                std::cerr << "Elastic averaging requires a center and at least one worker.\n";
                MPI_Finalize();
                return 1;
            }
        }
        train(experiment, size, rank);
        if (initialized) MPI_Finalize();
    } catch (const std::exception& error) {
        std::cerr << argv[0] << " (rank " << rank << ") " << error.what() << '\n';
        if (initialized) MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
