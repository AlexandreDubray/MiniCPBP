package minicpbp.examples;

import java.util.Scanner;
import java.io.File;
import java.io.FileNotFoundException;
import java.util.List;

import java.io.*;
import java.util.*;
import java.util.stream.Collectors;
import static minicpbp.cp.Factory.*;
import minicpbp.engine.core.Constraint;
import minicpbp.engine.core.IntVar;
import minicpbp.engine.core.Solver;

public class NeuralSudoku {

    static final int N = 9;
    static final int CELLS = 81;

    public static void main(String[] args) throws Exception {

        if (args.length != 2 && args.length != 3) {
            throw new IllegalArgumentException(String.format("Usage: [input] nbBpIter NeuralWeight (%d arguments given)", args.length));
        }

        int bpIters = -1;        // default
        double weight = -1;   // default

        Scanner scanner = null;
        if (args.length == 3) {
            // Read input from file
            try {
                File file = new File(args[0]);
                scanner = new Scanner(file);
            } catch (FileNotFoundException e) {
            }
            bpIters = Integer.parseInt(args[1]);
            weight = Float.parseFloat(args[2]);
        } else {
            // Read input from stdin
            bpIters = Integer.parseInt(args[0]);
            weight = Float.parseFloat(args[1]);
            scanner = new Scanner(System.in);
        }

        double [][] probs = new double[CELLS][N];
	for (int cell = 0; cell < CELLS; cell++) {
	    for (int value = 0; value < N; value++) {
		probs[cell][value] = scanner.nextFloat();
	    }
	}
	probs = runCPBP(probs, bpIters, weight);
        System.out.println(Arrays.stream(probs)
                .flatMapToDouble(Arrays::stream)
                .mapToObj(String::valueOf)
                .collect(Collectors.joining(" ")));
    }


    static double[][] runCPBP(double[][] probs, int bpIters, double weight) {

        Solver cp = makeSolver(false);

        IntVar[] x = makeIntVarArray(cp, CELLS, 1, 9);

        // -------------------------
        // Sudoku constraints
        // -------------------------

        // rows
        for (int r = 0; r < N; r++) {

            IntVar[] row = new IntVar[N];

            for (int c = 0; c < N; c++) {
                row[c] = x[r * N + c];
            }

            cp.post(allDifferent(row));
        }

        // columns
        for (int c = 0; c < N; c++) {

            IntVar[] col = new IntVar[N];

            for (int r = 0; r < N; r++) {
                col[r] = x[r * N + c];
            }

            cp.post(allDifferent(col));
        }

        // 3x3 blocks
        for (int br = 0; br < 3; br++) {

            for (int bc = 0; bc < 3; bc++) {

                IntVar[] block = new IntVar[N];
                int idx = 0;

                for (int r = 0; r < 3; r++) {

                    for (int c = 0; c < 3; c++) {

                        int cell = (br * 3 + r) * N + (bc * 3 + c);
                        block[idx++] = x[cell];

                    }
                }

                cp.post(allDifferent(block));
            }
        }

        // -------------------------
        // Neural oracle constraints
        // -------------------------

        int[] values = {1,2,3,4,5,6,7,8,9};

        for (int i = 0; i < CELLS; i++) {

            double[] scores = probs[i];

            Constraint oracleConstraint = oracle(x[i], values, scores);

            oracleConstraint.setWeight(weight);

            cp.post(oracleConstraint);
        }

        // -------------------------
        // Belief Propagation
        // -------------------------

        cp.fixPoint();
        cp.vanillaBP(bpIters);

        // -------------------------
        // Extract marginals
        // -------------------------

        double[][] refined = new double[CELLS][N];

        for (int i = 0; i < CELLS; i++) {

            x[i].normalizeMarginals();

            for (int v = 1; v <= N; v++) {

                refined[i][v - 1] = x[i].marginal(v);

            }
        }

        return refined;
    }
}
