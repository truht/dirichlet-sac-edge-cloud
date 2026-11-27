/*
 * Title:        EdgeCloudSim - Baseline Main Application (persistent battery)
 *
 * Description:
 * Entry point for the non-learning baseline comparison (round-robin-style
 * fixed rules: GPU_LOAD_BASED, LATENCY_BASED, COMBINED, RANDOM). No
 * Python/socket involved.
 *
 * PERSISTENT-BATTERY REVISION (2026-08-30): the original version ran
 * exactly one ~10-min CloudSim simulation per process, so a host's
 * battery essentially never had enough time to drain to isDead() within
 * a single evaluation window -- baseline was therefore never actually
 * tested against the same long-run battery depletion the SAC/
 * charge-discharge track experiences over hundreds of training episodes,
 * making a "which policy handles battery stress better" comparison
 * unfair by construction, not just by device-count/gpu_flops (see
 * CONFIG_BY_EXPERIMENT.md,
 * Section 3 for that earlier, now-fixed, confound).
 *
 * This version runs maxEpisodes CloudSim simulations back-to-back inside
 * ONE process, sharing ONE EdgeEnergyManager instance across all of them
 * (constructed once, before the loop -- same holder-array pattern as
 * DRLMainApp/DRLScenarioFactory/DRLEdgeOrchestrator), so battery levels
 * persist and can genuinely reach isDead() and (per the charge-discharge
 * model) recover, exactly like the SAC comparison this exists to be fair
 * against. "seedNumber" replaces the old "iterationNumber" -- same role
 * (distinguishes independent parallel runs, used in output paths/labels),
 * just renamed since each one is now a full multi-episode run, not a
 * single-shot iteration.
 *
 * Usage (CLI): config edgeDevices applications outputFolder policy seedNumber maxEpisodes
 *
 * Licence:      GPL - http://www.gnu.org/copyleft/gpl.html
 */

package edu.boun.edgecloudsim.applications.baseline_app;

import java.io.File;
import java.text.DateFormat;
import java.text.SimpleDateFormat;
import java.util.Calendar;
import java.util.Date;

import org.cloudbus.cloudsim.Log;
import org.cloudbus.cloudsim.core.CloudSim;

import edu.boun.edgecloudsim.baseline.BaselineScenarioFactory;
import edu.boun.edgecloudsim.core.SimManager;
import edu.boun.edgecloudsim.core.SimSettings;
import edu.boun.edgecloudsim.drl.EdgeEnergyManager;
import edu.boun.edgecloudsim.utils.SimLogger;

public class BaselineMainApp {

    public static final int EXPECTED_NUM_OF_ARGS = 7;
    public static final String APPLICATION_FOLDER = "baseline_app";

    public static void main(String[] args) throws Exception {
        Log.disable();
        SimLogger.enablePrintLog();

        String configFile, outputFolder, edgeDevicesFile, applicationsFile, policy;
        int seedNumber, maxEpisodes;

        if (args.length == EXPECTED_NUM_OF_ARGS) {
            configFile       = args[0];
            edgeDevicesFile  = args[1];
            applicationsFile = args[2];
            outputFolder     = args[3];
            policy           = args[4];
            seedNumber       = Integer.parseInt(args[5]);
            maxEpisodes      = Integer.parseInt(args[6]);
        } else {
            SimLogger.printLine("Usage: config edgeDevices applications outputFolder policy seedNumber maxEpisodes");
            System.exit(1);
            return;
        }

        SimSettings SS = SimSettings.getInstance();
        if (!SS.initialize(configFile, edgeDevicesFile, applicationsFile)) {
            SimLogger.printLine("Cannot initialize simulation settings!");
            System.exit(0);
        }

        int numOfMobileDevice = SS.getMinNumOfMobileDev();
        String[] scenarios = SS.getSimulationScenarios();
        String scenario = scenarios.length > 0 ? scenarios[0] : "BASELINE_SCENARIO";
        String seedLabel = policy + "-seed" + seedNumber;

        // REBOOT-RESILIENCE (2026-09-20): non-learning baseline has no model to
        // checkpoint, but its persistent battery state (the whole point of this
        // multi-episode design, see class doc) previously lived ONLY in RAM --
        // a killed/rebooted process lost everything and had to restart every
        // combo at episode 1 with a fresh 100% battery, no matter how many
        // hundreds of episodes it had already run. Now: after every completed
        // episode, current battery + episode number are written to small state
        // files next to this seed's output; on startup, if they exist, resume
        // from there instead of episode 1. Best-effort throughout -- any read/
        // write failure just falls back to a fresh start, never crashes the run.
        String stateFile = outputFolder + "/" + seedLabel + "_state.txt";
        String episodeMarkerFile = outputFolder + "/" + seedLabel + "_episode.txt";
        int startEpisode = 1;
        File epFile = new File(episodeMarkerFile);
        if (epFile.exists()) {
            try {
                String saved = new String(java.nio.file.Files.readAllBytes(epFile.toPath())).trim();
                startEpisode = Integer.parseInt(saved) + 1;
            } catch (Exception e) {
                startEpisode = 1;
            }
        }

        DateFormat df = new SimpleDateFormat("dd/MM/yyyy HH:mm:ss");
        Date batchStart = Calendar.getInstance().getTime();
        SimLogger.printLine("Baseline (" + seedLabel + ") started at " + df.format(batchStart));
        SimLogger.printLine("Duration per episode: " + SS.getSimulationTime() / 60 + " min"
                + " (warm up: " + SS.getWarmUpPeriod() / 60 + " min)"
                + " - #devices: " + numOfMobileDevice
                + " - Max_Episodes: " + maxEpisodes);
        if (startEpisode > 1) {
            SimLogger.printLine("RESUMING from episode " + startEpisode + " (found " + episodeMarkerFile + ")");
        }
        SimLogger.printLine("----------------------------------------------------------------------");

        // PERSISTENT-BATTERY: shared across every episode below -- constructed
        // lazily inside BaselineEdgeOrchestrator.startEntity() on episode 1
        // (real per-host power_w values aren't known until VM objects exist),
        // this array is just the shared slot every episode's factory is handed.
        EdgeEnergyManager[] energyManagerHolder = new EdgeEnergyManager[1];

        for (int episode = startEpisode; episode <= maxEpisodes; episode++) {
            String episodeOutputFolder = outputFolder + "/" + seedLabel + "/ep" + episode;
            if (SS.getFileLoggingEnabled()) {
                SimLogger.enableFileLog();
                File dir = new File(episodeOutputFolder);
                if (!dir.exists()) {
                    dir.mkdirs();
                }
            }
            SimLogger.getInstance().simStarted(episodeOutputFolder, "SIMRESULT_BASELINE_" + seedLabel + "_ep" + episode);

            CloudSim.init(2, Calendar.getInstance(), false, 0.01);
            BaselineScenarioFactory factory = new BaselineScenarioFactory(
                    numOfMobileDevice, SS.getSimulationTime(), policy, scenario, seedLabel,
                    episode, energyManagerHolder, stateFile);
            SimManager manager = new SimManager(factory, numOfMobileDevice, scenario, policy);
            manager.startSimulation();

            // REBOOT-RESILIENCE: persist battery + episode number after EVERY
            // episode (not periodically) -- episodes already take minutes, so
            // the extra write is negligible, and it caps the worst-case loss
            // from a mid-run kill/reboot at exactly one in-progress episode.
            if (energyManagerHolder[0] != null) {
                energyManagerHolder[0].saveState(stateFile);
            }
            try (java.io.PrintWriter pw = new java.io.PrintWriter(new java.io.FileWriter(episodeMarkerFile))) {
                pw.print(episode);
            } catch (java.io.IOException e) {
                SimLogger.printLine("BaselineMainApp: failed to write " + episodeMarkerFile + ": " + e.getMessage());
            }

            if (episode == 1 || episode % 10 == 0) {
                SimLogger.printLine("Episode " + episode + "/" + maxEpisodes + " finished.");
            }
        }

        Date batchEnd = Calendar.getInstance().getTime();
        SimLogger.printLine("----------------------------------------------------------------------");
        SimLogger.printLine("Baseline (" + seedLabel + ") finished at " + df.format(batchEnd)
                + " after " + maxEpisodes + " episode(s).");
    }
}
