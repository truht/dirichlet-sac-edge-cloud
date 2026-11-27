/*
 * Title:        EdgeCloudSim - BaselineEdgeOrchestrator
 *
 * Description:
 * Non-learning offload orchestrator used as a comparison baseline against
 * DRLEdgeOrchestrator (SAC). Ports the 4 fixed decision rules already used
 * in edu.boun.edgecloudsim.gpu_ai.AIEdgeOrchestrator (GPU_LOAD_BASED,
 * LATENCY_BASED, COMBINED, RANDOM) onto the SAME resource-tracking track
 * DRLEdgeOrchestrator uses (gpu_dual / DualChannelScheduler), instead of
 * the older gpu_ai/AITask/AIWorkloadCalculator track those 3 rules were
 * originally written against -- the two tracks measure GPU load
 * differently, so porting the decision LOGIC onto the same track the SAC
 * results are measured on is required for a fair comparison (see paper
 * discussion: reusing the old track's numbers directly would compare
 * across two different simulated environments, not just two decision
 * policies).
 *
 * Unlike DRLEdgeOrchestrator there is no N-host routing matrix: a task goes
 * to its own home Edge host or, if the home host violates the policy's
 * own criterion, to an alternate (neighbouring) Edge host, with Cloud as
 * the last resort (see decideTargetHost / findBestAlternateHost below).
 * The decision rules are fixed and rule-based; that is a genuine,
 * expected difference from the learned DRL policy, not a bug.
 *
 * Tracks the exact same metrics DRLEdgeOrchestrator/train.py compute
 * (CVaR_0.90, Jain's Fairness over battery, drop_count, cloud_fraction,
 * edge_balance) so results are directly comparable -- ported here in Java
 * since there is no Python side for a non-learning policy.
 *
 * Licence:      GPL - http://www.gnu.org/copyleft/gpl.html
 */

package edu.boun.edgecloudsim.baseline;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.cloudbus.cloudsim.Host;
import org.cloudbus.cloudsim.Vm;
import org.cloudbus.cloudsim.core.CloudSim;
import org.cloudbus.cloudsim.core.SimEvent;

import edu.boun.edgecloudsim.cloud_server.CloudVM;
import edu.boun.edgecloudsim.core.SimManager;
import edu.boun.edgecloudsim.core.SimSettings;
import edu.boun.edgecloudsim.drl.EdgeEnergyManager;
import edu.boun.edgecloudsim.edge_client.CpuUtilizationModel_Custom;
import edu.boun.edgecloudsim.edge_client.Task;
import edu.boun.edgecloudsim.edge_orchestrator.EdgeOrchestrator;
import edu.boun.edgecloudsim.edge_server.EdgeHost;
import edu.boun.edgecloudsim.edge_server.EdgeVM;
import edu.boun.edgecloudsim.gpu_dual.DualChannelEdgeVm;
import edu.boun.edgecloudsim.utils.SimLogger;
import edu.boun.edgecloudsim.utils.SimUtils;

public class BaselineEdgeOrchestrator extends EdgeOrchestrator {

    /** Same time-slot length as DRLEdgeOrchestrator -- keeps avg_cvar/avg_fairness computed
     *  the same way (averaged over slots), so the printed metrics are apples-to-apples. */
    private static final double DELTA_T_SECONDS = 5.0;
    private static final int TICK_TAG = 300002; // offset from DRLEdgeOrchestrator's own tag

    /**
     * SLA used by LATENCY_BASED/COMBINED -- matches applications.xml's <max_delay_requirement>.
     * RAISED 2026-09-19 from 0.1 (100ms) to 0.3 (300ms): 0.1 was calibrated back when
     * gpu_flops=10178 (raw compute ~75ms, under 100ms) -- never revisited when gpu_flops
     * was later raised to 30000 for the "hybrid" GPU-stress config (raw compute
     * 30000/135000 = 222ms), leaving a threshold BELOW the achievable floor on every
     * host (homogeneous hardware). No amount of routing (home, neighbor, or queueing-
     * aware latency) can ever satisfy an SLA under the floor -- LATENCY_BASED/COMBINED
     * collapsed to 100% cloud regardless of load. 0.3s clears the 222ms floor with
     * margin while still being tight enough for the M/M/1 queueing inflation in
     * estimateEdgeLatencySeconds() to push busy hosts over it.
     */
    private static final double SLA_SECONDS = 0.3;
    /** GPU-overload threshold used by GPU_LOAD_BASED/COMBINED -- matches AIEdgeOrchestrator's own. */
    private static final double GPU_OVERLOAD_PCT = 90.0;

    private final String iterationLabel;
    private final int episode;
    /**
     * PERSISTENT-BATTERY BASELINE (2026-08-30): shared across episodes, same
     * holder pattern as DRLEdgeOrchestrator -- constructed exactly once
     * (BaselineMainApp, before the episode loop) so battery levels persist
     * across the whole multi-episode run instead of resetting every episode,
     * matching the SAC/charge-discharge track's environment exactly. Without
     * this, a single ~10-min baseline run never accumulates enough drain to
     * reach isDead(), understating how baseline copes with real long-run
     * battery depletion (see CONFIG_BY_EXPERIMENT.md).
     */
    private final EdgeEnergyManager[] energyManagerHolder;
    /** REBOOT-RESILIENCE (2026-09-20): path to persist/restore battery state; null = feature off. */
    private final String stateFilePath;
    private int numberOfHost;
    private EdgeEnergyManager energyManager;
    private Map<Integer, Integer> wlanToHostId;

    private int timeSlot;
    private int tMaxSlots;

    // Per-slot accumulators (reset every tick, mirrors DRLEdgeOrchestrator).
    private final List<Double> completedLatenciesMs = new ArrayList<>();
    /** Split dead-battery vs VRAM-full drops, same reasoning as DRLEdgeOrchestrator's split. */
    private int dropDeadThisSlot = 0;
    private int dropVramThisSlot = 0;
    private int cloudRoutedCountThisSlot = 0;
    private int edgeRoutedCountThisSlot = 0;
    private final Map<Integer, Double> vmCpuBusySecThisSlot = new HashMap<>();
    private final Map<Integer, Double> vmGpuBusySecThisSlot = new HashMap<>();

    /** cloudletId -> chosen device id (EDGE home host or CLOUD), bridges getDeviceToOffload -> getVmToOffload. */
    private final Map<Integer, Integer> pendingDeviceChoice = new HashMap<>();

    // Whole-episode accumulators for the final printed summary line.
    private double cvarSum = 0.0;
    private double fairnessSum = 0.0;
    private int dropDeadTotal = 0;
    private int dropVramTotal = 0;
    private int cloudTotal = 0;
    private int edgeTotal = 0;
    /** hostId -> total tasks routed there, whole episode -- for edge_balance (Jain's Fairness over routing mass). */
    private final Map<Integer, Integer> edgeIncomingTotal = new HashMap<>();

    public BaselineEdgeOrchestrator(String policy, String simScenario, String iterationLabel,
                                     int episode, EdgeEnergyManager[] energyManagerHolder,
                                     String stateFilePath) {
        super(policy, simScenario);
        this.iterationLabel = iterationLabel;
        this.episode = episode;
        this.energyManagerHolder = energyManagerHolder;
        this.stateFilePath = stateFilePath;
    }

    @Override
    public void initialize() {
        numberOfHost = SimSettings.getInstance().getNumOfEdgeHosts();
        tMaxSlots = (int) Math.floor(usableSeconds() / DELTA_T_SECONDS);
    }

    private double usableSeconds() {
        SimSettings ss = SimSettings.getInstance();
        return ss.getSimulationTime() - ss.getWarmUpPeriod();
    }

    @Override
    public void startEntity() {
        wlanToHostId = buildWlanToHostMap();
        if (energyManagerHolder[0] == null) {
            energyManagerHolder[0] = new EdgeEnergyManager(buildPowerBudgetPerHost(), usableSeconds());
            if (stateFilePath != null && energyManagerHolder[0].loadStateIfPresent(stateFilePath)) {
                SimLogger.printLine("BaselineEdgeOrchestrator: resumed battery state from " + stateFilePath);
            }
        }
        energyManager = energyManagerHolder[0];
        schedule(getId(), usableSeconds() > 0 ? DELTA_T_SECONDS : 0, TICK_TAG);
    }

    @Override
    public void processEvent(SimEvent ev) {
        if (ev.getTag() == TICK_TAG) {
            onTimeSlotTick();
        }
    }

    @Override
    public void shutdownEntity() { /* nothing to close -- no socket */ }

    private Map<Integer, Integer> buildWlanToHostMap() {
        Map<Integer, Integer> map = new HashMap<>();
        int hostId = 0;
        for (org.cloudbus.cloudsim.Datacenter dc : SimManager.getInstance()
                .getEdgeServerManager().getDatacenterList()) {
            for (Host h : dc.getHostList()) {
                int wlanId = ((EdgeHost) h).getLocation().getServingWlanId();
                map.put(wlanId, hostId);
                hostId++;
            }
        }
        return map;
    }

    private double[] buildPowerBudgetPerHost() {
        double[] powerW = new double[numberOfHost];
        for (int i = 0; i < numberOfHost; i++) {
            List<EdgeVM> vms = getVmList(i);
            powerW[i] = (!vms.isEmpty() && vms.get(0) instanceof DualChannelEdgeVm)
                    ? ((DualChannelEdgeVm) vms.get(0)).getPowerW()
                    : 15.0;
        }
        return powerW;
    }

    private void onTimeSlotTick() {
        timeSlot++;
        boolean done = timeSlot >= tMaxSlots;

        for (int i = 0; i < numberOfHost; i++) {
            double combinedUtilPct = 0.5 * computeCpuUsedPct(i) + 0.5 * computeGpuUsedPct(i);
            energyManager.tick(i, combinedUtilPct, DELTA_T_SECONDS);
        }

        // Per-slot CVaR/fairness -- same formulas as reward.py (compute_cvar/jain_fairness),
        // ported to Java since there is no Python side for a non-learning policy.
        cvarSum += computeCvar(completedLatenciesMs, 0.90);
        double[] energy = new double[numberOfHost];
        for (int i = 0; i < numberOfHost; i++) energy[i] = energyManager.getRemainingPct(i);
        fairnessSum += jainFairness(energy);
        dropDeadTotal += dropDeadThisSlot;
        dropVramTotal += dropVramThisSlot;
        cloudTotal += cloudRoutedCountThisSlot;
        edgeTotal += edgeRoutedCountThisSlot;

        completedLatenciesMs.clear();
        dropDeadThisSlot = 0;
        dropVramThisSlot = 0;
        cloudRoutedCountThisSlot = 0;
        edgeRoutedCountThisSlot = 0;
        vmCpuBusySecThisSlot.clear();
        vmGpuBusySecThisSlot.clear();

        if (!done) {
            schedule(getId(), DELTA_T_SECONDS, TICK_TAG);
        } else {
            printEpisodeSummary();
        }
    }

    /** Same formula as reward.py's compute_cvar: mean of the top (1-beta) tail of sorted latencies. */
    private double computeCvar(List<Double> latenciesMs, double beta) {
        if (latenciesMs.isEmpty()) return 0.0;
        List<Double> sorted = new ArrayList<>(latenciesMs);
        java.util.Collections.sort(sorted);
        int m = sorted.size();
        int k = Math.max(1, Math.min((int) Math.ceil(m * beta), m));
        double sum = 0.0;
        for (int idx = k - 1; idx < m; idx++) sum += sorted.get(idx);
        return sum / (m - (k - 1));
    }

    /** Same formula as reward.py's jain_fairness. */
    private double jainFairness(double[] values) {
        double total = 0.0, sumSq = 0.0;
        for (double v : values) { total += v; sumSq += v * v; }
        if (total <= 1e-9) return 1.0;
        return (total * total) / (values.length * sumSq);
    }

    private void printEpisodeSummary() {
        double avgCvar = cvarSum / timeSlot;
        double avgFairness = fairnessSum / timeSlot;
        int routedTotal = cloudTotal + edgeTotal;
        double cloudFraction = routedTotal > 0 ? (cloudTotal / (double) routedTotal) : 0.0;

        int total = 0;
        for (int v : edgeIncomingTotal.values()) total += v;
        double edgeBalance;
        double shareMin, shareMax;
        if (total > 0) {
            double[] shares = new double[numberOfHost];
            for (int i = 0; i < numberOfHost; i++) {
                shares[i] = edgeIncomingTotal.getOrDefault(i, 0);
            }
            edgeBalance = jainFairness(shares);
            double min = Double.MAX_VALUE, max = 0.0;
            for (double s : shares) {
                double frac = s / total;
                min = Math.min(min, frac);
                max = Math.max(max, frac);
            }
            shareMin = min; shareMax = max;
        } else {
            edgeBalance = 1.0; shareMin = 0.0; shareMax = 0.0;
        }

        int dropTotal = dropDeadTotal + dropVramTotal;
        SimLogger.printLine(String.format(
                "[baseline %-14s ep%4d] slots=%4d avg_cvar=%8.2fms avg_fairness=%.3f "
                        + "drops=%5d(dead=%5d,vram=%5d) cloud%%=%5.1f edge_balance=%.3f edge_share=[%4.1f%%,%4.1f%%] "
                        + "bat=[%5.1f%%,%5.1f%%,mean%5.1f%%]",
                iterationLabel, episode, timeSlot, avgCvar, avgFairness,
                dropTotal, dropDeadTotal, dropVramTotal,
                cloudFraction * 100, edgeBalance, shareMin * 100, shareMax * 100,
                energyManager.getMinRemainingPct(), energyManager.getMaxRemainingPct(),
                energyManager.getMeanRemainingPct()));
    }

    // =======================================================================
    // Policy dispatch (Algorithm-2-equivalent decision) -- ported from
    // AIEdgeOrchestrator, reading load off the gpu_dual track instead of
    // AIWorkloadCalculator.
    // =======================================================================

    @Override
    public int getDeviceToOffload(Task task) {
        int homeHostId = resolveHomeHostId(task);
        int targetHostId = decideTargetHost(homeHostId, task);

        if (targetHostId == SimSettings.CLOUD_DATACENTER_ID) {
            cloudRoutedCountThisSlot++;
            pendingDeviceChoice.put(task.getCloudletId(), SimSettings.CLOUD_DATACENTER_ID);
            return SimSettings.CLOUD_DATACENTER_ID;
        }
        edgeRoutedCountThisSlot++;
        edgeIncomingTotal.merge(targetHostId, 1, Integer::sum);
        pendingDeviceChoice.put(task.getCloudletId(), targetHostId);
        return SimSettings.GENERIC_EDGE_DEVICE_ID;
    }

    /**
     * NEIGHBOR FALLBACK (2026-09-19): returns the actual edge host to use (home,
     * a neighbor, -- or CLOUD_DATACENTER_ID as last resort), instead of the old
     * binary decide()->cloud-or-home. If the home host violates the policy's
     * own criterion, scan every OTHER edge host for one that satisfies it
     * instead of falling straight to cloud -- fixes LATENCY_BASED/COMBINED's
     * previous 100%-cloud collapse under gpu_flops=30000 (home almost always
     * violates the 100ms SLA there, so with no fallback every task went
     * straight to cloud, edge_share stuck at 0%), and narrows the routing-scope
     * gap vs. SAC (DRLEdgeOrchestrator can already target any host). Still
     * 100% rule-based: uses only the policy's own named signal (GPU%/latency),
     * never battery -- that boundary is deliberate, see findBestAlternateHost.
     */
    private int decideTargetHost(int homeHostId, Task task) {
        switch (policy) {
            case "GPU_LOAD_BASED":
                if (computeGpuUsedPct(homeHostId) < GPU_OVERLOAD_PCT) return homeHostId;
                return findBestAlternateHost(homeHostId, task, Criterion.GPU);
            case "LATENCY_BASED":
                if (estimateEdgeLatencySeconds(homeHostId, task) <= SLA_SECONDS) return homeHostId;
                return findBestAlternateHost(homeHostId, task, Criterion.LATENCY);
            case "COMBINED":
                boolean homeOk = computeGpuUsedPct(homeHostId) < GPU_OVERLOAD_PCT
                        && estimateEdgeLatencySeconds(homeHostId, task) <= SLA_SECONDS;
                if (homeOk) return homeHostId;
                return findBestAlternateHost(homeHostId, task, Criterion.BOTH);
            case "RANDOM":
                return SimUtils.getRandomDoubleNumber(0, 1) < 0.5
                        ? SimSettings.CLOUD_DATACENTER_ID : homeHostId;
            default:
                SimLogger.printLine("BaselineEdgeOrchestrator: unknown policy '" + policy + "'. Terminating.");
                System.exit(1);
                return SimSettings.CLOUD_DATACENTER_ID;
        }
    }

    private enum Criterion { GPU, LATENCY, BOTH }

    /**
     * Scans every edge host OTHER than home, re-evaluated fresh at call time
     * (no caching across tasks in the same slot -- CloudSim processes events
     * sequentially, so a later task's scan already reflects load from earlier
     * tasks just routed this slot; this alone prevents every overloaded task
     * from herding onto the same "best" neighbor, no extra bookkeeping
     * needed). Returns the host that best satisfies this policy's OWN
     * criterion (lowest GPU%% / lowest estimated latency / both for COMBINED),
     * or CLOUD_DATACENTER_ID only if EVERY other host also violates it --
     * cloud is the last resort now, not the first. Deliberately does NOT
     * consider battery/energy here: that visibility is SAC's distinguishing
     * feature (state includes E_i^t), and giving the rule-based baselines the
     * same visibility would blur the fairness boundary the whole comparison
     * depends on -- these policies stay exactly as "dumb" as their name says,
     * just with a wider (still purely load/latency-based) search.
     */
    private int findBestAlternateHost(int homeHostId, Task task, Criterion criterion) {
        int best = -1;
        double bestScore = Double.MAX_VALUE;
        for (int h = 0; h < numberOfHost; h++) {
            if (h == homeHostId) continue;
            double score;
            boolean ok;
            switch (criterion) {
                case GPU:
                    score = computeGpuUsedPct(h);
                    ok = score < GPU_OVERLOAD_PCT;
                    break;
                case LATENCY:
                    score = estimateEdgeLatencySeconds(h, task);
                    ok = score <= SLA_SECONDS;
                    break;
                case BOTH:
                default:
                    double gpu = computeGpuUsedPct(h);
                    double lat = estimateEdgeLatencySeconds(h, task);
                    score = Math.max(gpu / GPU_OVERLOAD_PCT, lat / SLA_SECONDS);
                    ok = gpu < GPU_OVERLOAD_PCT && lat <= SLA_SECONDS;
                    break;
            }
            // VRAM GATE (2026-09-19): a candidate that clears the GPU/latency bar but
            // has no VRAM room for THIS task is not actually usable -- without this,
            // early testing showed neighbor-fallback roughly DOUBLING vram-drops
            // (e.g. 24k->51k per episode at 2000 devices) by piling redirected tasks
            // onto whichever host looked "best" on load alone, ignoring whether it
            // could actually admit the task. Reuses the exact same canFitVram() check
            // selectVmWithVramFit() already applies on final admission, just earlier.
            if (ok && !hostHasVramRoom(h, task.getVramRequired())) {
                ok = false;
            }
            if (ok && score < bestScore) {
                bestScore = score;
                best = h;
            }
        }
        return (best == -1) ? SimSettings.CLOUD_DATACENTER_ID : best;
    }

    /** True if ANY VM on hostId currently has room for vramMB (mirrors selectVmWithVramFit's fit check). */
    private boolean hostHasVramRoom(int hostId, long vramMB) {
        for (EdgeVM vm : getVmList(hostId)) {
            if (vm instanceof DualChannelEdgeVm && ((DualChannelEdgeVm) vm).canFitVram(vramMB)) {
                return true;
            }
        }
        return false;
    }

    /**
     * Estimated end-to-end GPU latency (seconds) for this task if routed to hostId,
     * used by LATENCY_BASED/COMBINED. FIXED 2026-09-19: raw compute time
     * (tensors/gpuMips) alone is IDENTICAL on every host when hardware is
     * homogeneous (every edge host has the same gpu_mips) -- it never reflects
     * how busy a host currently is, which made LATENCY_BASED collapse to 100%
     * cloud (home "looks" overloaded by a static number that's the same
     * everywhere) and made findBestAlternateHost's neighbor scan pointless
     * (every host "answers" identically). Fix: inflate by an M/M/1 queueing
     * factor 1/(1-utilization) -- see EdgeCloudSim_ModellingGuide.pdf pp.106-111,
     * Case 1: E(T) = 1/(mu-lambda) = serviceTime/(1-utilization) with
     * utilization=lambda/mu. Reuses computeGpuUsedPct(), the same real
     * current-load signal GPU_LOAD_BASED already keys off -- busier hosts now
     * show a genuinely higher estimate, so both the home-host check and the
     * neighbor scan can actually tell hosts apart.
     */
    private double estimateEdgeLatencySeconds(int hostId, Task task) {
        List<EdgeVM> vms = getVmList(hostId);
        if (vms.isEmpty() || !(vms.get(0) instanceof DualChannelEdgeVm)) return 0.0;
        DualChannelEdgeVm vm = (DualChannelEdgeVm) vms.get(0);
        long tensors = task.getTensors();
        long gpuMips = vm.getGpuMips();
        double rawComputeSeconds = (tensors > 0 && gpuMips > 0) ? tensors / (double) gpuMips : 0.0;
        double utilization = Math.min(0.99, computeGpuUsedPct(hostId) / 100.0); // cap: avoid /~0 blowup
        return rawComputeSeconds / (1.0 - utilization);
    }

    private int resolveHomeHostId(Task task) {
        Integer homeHostId = wlanToHostId.get(task.getSubmittedLocation().getServingWlanId());
        if (homeHostId == null) {
            SimLogger.printLine("BaselineEdgeOrchestrator: no host found for wlan_id="
                    + task.getSubmittedLocation().getServingWlanId() + "; defaulting to host 0");
            return 0;
        }
        return homeHostId;
    }

    // =======================================================================
    // VM selection -- always "local" (own home host), matching AIEdgeOrchestrator's
    // binary edge-or-cloud design (no cross-host redistribution). VRAM is checked
    // here too (task simply drops if its own home host has no room), unlike
    // DRLEdgeOrchestrator where local admission is unconditional -- there is no
    // "remote, so check VRAM" distinction to make here since baseline never
    // routes remotely, so the VRAM constraint (Algorithm 2, Constraint C5) is
    // applied on every edge admission to keep the drop mechanism meaningful.
    // =======================================================================

    @Override
    public Vm getVmToOffload(Task task, int deviceId) {
        Integer chosen = pendingDeviceChoice.remove(task.getCloudletId());
        if (chosen == null) {
            SimLogger.printLine("BaselineEdgeOrchestrator: no cached routing decision for cloudlet "
                    + task.getCloudletId());
            return null;
        }

        if (deviceId == SimSettings.CLOUD_DATACENTER_ID) {
            return selectLeastLoadedCloudVm(task);
        }

        int hostId = chosen;
        if (energyManager.isDead(hostId)) {
            dropDeadThisSlot++;
            return null;
        }

        long vramMB = task.getVramRequired();
        EdgeVM vm = selectVmWithVramFit(task, hostId, vramMB);
        if (vm == null) {
            dropVramThisSlot++;
            return null;
        }
        admit(vm, task, vramMB);
        return vm;
    }

    private void admit(EdgeVM vm, Task task, long vramMB) {
        if (vm instanceof DualChannelEdgeVm) {
            DualChannelEdgeVm dcVm = (DualChannelEdgeVm) vm;
            long cpuMi = task.getCloudletLength();
            long tensors = task.getTensors();
            long cpuMips = dcVm.getCpuMips();
            long gpuMips = dcVm.getGpuMips();
            double cpuTime = cpuMips > 0 ? cpuMi / (double) cpuMips : 0.0;
            double gpuTime = (tensors > 0 && gpuMips > 0) ? tensors / (double) gpuMips : 0.0;
            vmCpuBusySecThisSlot.merge(vm.getId(), cpuTime, Double::sum);
            vmGpuBusySecThisSlot.merge(vm.getId(), gpuTime, Double::sum);
            dcVm.allocateVram(vramMB);
        }
    }

    private EdgeVM selectVmWithVramFit(Task task, int hostId, long vramMB) {
        EdgeVM selected = null;
        double bestAvailable = -1.0;
        for (EdgeVM vm : getVmList(hostId)) {
            if (!(vm instanceof DualChannelEdgeVm) || !((DualChannelEdgeVm) vm).canFitVram(vramMB)) {
                continue;
            }
            double required = ((CpuUtilizationModel_Custom) task.getUtilizationModelCpu())
                    .predictUtilization(vm.getVmType());
            double available = 100.0 - vm.getCloudletScheduler().getTotalUtilizationOfCpu(CloudSim.clock());
            if (required <= available && available > bestAvailable) {
                selected = vm;
                bestAvailable = available;
            }
        }
        return selected;
    }

    private Vm selectLeastLoadedCloudVm(Task task) {
        Vm selected = null;
        double bestAvailable = 0.0;
        List<Host> list = SimManager.getInstance().getCloudServerManager().getDatacenter().getHostList();
        for (int h = 0; h < list.size(); h++) {
            List<CloudVM> vms = SimManager.getInstance().getCloudServerManager().getVmList(h);
            for (CloudVM vm : vms) {
                double required = ((CpuUtilizationModel_Custom) task.getUtilizationModelCpu())
                        .predictUtilization(vm.getVmType());
                double available = 100.0 - vm.getCloudletScheduler().getTotalUtilizationOfCpu(CloudSim.clock());
                if (required <= available && available > bestAvailable) {
                    selected = vm;
                    bestAvailable = available;
                }
            }
        }
        return selected;
    }

    // =======================================================================
    // Load-tracking helpers (identical formulas to DRLEdgeOrchestrator's)
    // =======================================================================

    private double computeGpuUsedPct(int hostId) {
        return averageBusyPct(hostId, vmGpuBusySecThisSlot);
    }

    private double computeCpuUsedPct(int hostId) {
        return averageBusyPct(hostId, vmCpuBusySecThisSlot);
    }

    private double averageBusyPct(int hostId, Map<Integer, Double> busySecByVm) {
        List<EdgeVM> vms = getVmList(hostId);
        if (vms.isEmpty()) return 0.0;
        double totalPct = 0.0;
        for (EdgeVM vm : vms) {
            double busySec = busySecByVm.getOrDefault(vm.getId(), 0.0);
            totalPct += Math.min(100.0, (busySec / DELTA_T_SECONDS) * 100.0);
        }
        return totalPct / vms.size();
    }

    private List<EdgeVM> getVmList(int hostId) {
        return SimManager.getInstance().getEdgeServerManager().getVmList(hostId);
    }

    // =======================================================================
    // Completion hook -- called by BaselineMobileDeviceManager.processCloudletReturn()
    // =======================================================================

    public void onTaskCompleted(Task task, double latencyMs) {
        completedLatenciesMs.add(latencyMs);
    }
}
