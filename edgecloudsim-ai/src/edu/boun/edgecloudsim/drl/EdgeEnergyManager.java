/*
 * Title:        EdgeCloudSim - EdgeEnergyManager
 *
 * Description:
 * Per-host battery/energy model used to compute E_i^t for the DRL
 * state vector and reward (Jain's Fairness term). Tracks a remaining
 * energy budget per Edge Host that drains as a function of utilization
 * AND continuously trickle-charges (CHARGE-DISCHARGE MODEL, see class
 * doc), flagging a host as "dead" (Constraint C5-style hard failure)
 * only if drain outpaces charge for long enough to hit zero.
 *
 * Licence:      GPL - http://www.gnu.org/copyleft/gpl.html
 */

package edu.boun.edgecloudsim.drl;

/**
 * Tracks per-host remaining battery energy CONTINUOUSLY ACROSS episodes
 * (no more per-episode reset — see CONFIG_BY_EXPERIMENT.md,
 * Section 2: under the old reset-every-episode design,
 * avg_fairness only
 * ever ranged ~0.994-1.000 (0.006 total headroom) -- too narrow relative
 * to episode-to-episode noise (~0.001-0.0013 SD) for any policy to show a
 * detectable effect on w2, regardless of routing quality. Root cause: 10
 * minutes is not enough simulated time for battery levels to diverge
 * meaningfully AND the reset erases whatever divergence did accumulate
 * every episode boundary.</p>
 *
 * <p>Power budget is read per-host from <power_w> in edge_devices.xml (via
 * {@code DualChannelEdgeVm.getPowerW()}, see DRLEdgeOrchestrator's
 * buildPowerBudgetPerHost()) rather than from a single shared value, so
 * hosts with different hardware profiles can drain at different rates and
 * the Jain's Fairness term across hosts stays meaningful.</p>
 *
 * <p>Power model per time-slot (CHARGE-DISCHARGE, two competing terms):
 * <pre>
 *   draw(t)   = P_idle + (P_max - P_idle) * utilization(t)
 *   charge(t) = CHARGE_RATE_FRACTION * P_max                      [NEW]
 *   E(t+1)    = clamp(E(t) - draw(t)*deltaSeconds + charge(t)*deltaSeconds, 0, capacity)
 * </pre>
 * This replaces the old reset-to-full-every-episode design. Because
 * charge(t) is a constant rate competing against a load-dependent draw(t),
 * each host settles toward its OWN stable equilibrium battery level
 * determined by its long-run average utilization -- busier hosts (more
 * routing skew) settle lower, idle hosts settle at the cap -- instead of
 * every host being forced back to 100% every 10 minutes regardless of how
 * it was actually used. The equilibrium utilization (draw == charge) is:
 *   util_eq = (CHARGE_RATE_FRACTION - IDLE_POWER_FRACTION) / (1 - IDLE_POWER_FRACTION)
 * CHARGE_RATE_FRACTION=0.145 with IDLE_POWER_FRACTION=0.10 targets
 * util_eq ≈ 5%, the midpoint of the ~3-7% utilization actually observed
 * in the main sweep -- so hosts both above and below typical load get
 * genuine headroom to diverge in either direction, not just crowd against
 * one edge of the range like the old reset design did.</p>
 *
 * <p><b>Convergence speed note:</b> capacityJ is still sized for "one
 * episode at 100% utilization" (see DEPLETION_FACTOR), but real
 * utilization is far below that, so approaching a new equilibrium after a
 * routing-policy shift takes many episodes' worth of simulated time, not
 * one -- this is expected and is exactly why callers must NOT reset
 * between episodes anymore (see DRLMainApp/DRLScenarioFactory/
 * DRLEdgeOrchestrator: the single EdgeEnergyManager instance must now be
 * constructed once, outside the per-episode loop, and passed down instead
 * of being rebuilt fresh in DRLEdgeOrchestrator.startEntity()).</p>
 */
public class EdgeEnergyManager {

    /** Fallback when <idle_power_fraction> is absent from edge_devices.xml's <energy_model>. */
    private static final double DEFAULT_IDLE_POWER_FRACTION = 0.10;

    /** Fallback when <charge_rate_fraction> is absent from edge_devices.xml's <energy_model>. */
    private static final double DEFAULT_CHARGE_RATE_FRACTION = 0.145;

    /** Fallback when <depletion_factor> is absent from edge_devices.xml's <energy_model>. */
    private static final double DEFAULT_DEPLETION_FACTOR = 0.9;

    /**
     * Fallback when <energy_floor_fraction> is absent. 0.0 == original behaviour
     * (battery can reach zero -> isDead() can fire). Set >0 (e.g. 0.05) in the
     * drain-only / no-charge baseline-neighbor experiment so a mis-calibrated
     * depletion_factor can never actually kill a host mid-run.
     */
    private static final double DEFAULT_ENERGY_FLOOR_FRACTION = 0.0;

    private final int numberOfHost;
    private final double[] maxPowerW;
    private final double[] idlePowerW;
    private final double[] chargeW;
    private final double[] capacityJ;
    private final double[] floorJ;
    private final double[] remainingJ;

    /**
     * All three ratios below now live in edge_devices.xml's top-level
     * <energy_model> block (same value for every host) instead of being
     * hardcoded, so a severity retune (see the 2026-08-29 log in that XML
     * comment) doesn't require a recompile. See class doc for the
     * equilibrium-utilization derivation and rationale for the tested
     * values (idle=0.10, charge=0.22, depletion=5.0).
     */
    private final double idlePowerFraction;
    private final double chargeRateFraction;
    private final double depletionFactor;
    private final double energyFloorFraction;

    /**
     * @param maxPowerWPerHost   power budget in Watts for each host, index-aligned
     *                           (from DualChannelEdgeVm.getPowerW(), see
     *                           DRLEdgeOrchestrator.buildPowerBudgetPerHost())
     * @param episodeDurationSec total simulated seconds per episode (T_max * deltaSeconds) --
     *                           still used only to size capacityJ (see class doc), not to
     *                           gate a reset anymore.
     */
    public EdgeEnergyManager(double[] maxPowerWPerHost, double episodeDurationSec) {
        org.w3c.dom.Element energyModelEl = readEnergyModelElement();
        this.idlePowerFraction = parseDoubleTag(energyModelEl, "idle_power_fraction", DEFAULT_IDLE_POWER_FRACTION);
        this.chargeRateFraction = parseDoubleTag(energyModelEl, "charge_rate_fraction", DEFAULT_CHARGE_RATE_FRACTION);
        this.depletionFactor = parseDoubleTag(energyModelEl, "depletion_factor", DEFAULT_DEPLETION_FACTOR);
        this.energyFloorFraction = parseDoubleTag(energyModelEl, "energy_floor_fraction", DEFAULT_ENERGY_FLOOR_FRACTION);

        this.numberOfHost = maxPowerWPerHost.length;
        this.maxPowerW = maxPowerWPerHost.clone();
        this.idlePowerW = new double[numberOfHost];
        this.chargeW = new double[numberOfHost];
        this.capacityJ = new double[numberOfHost];
        this.floorJ = new double[numberOfHost];
        this.remainingJ = new double[numberOfHost];
        for (int i = 0; i < numberOfHost; i++) {
            idlePowerW[i] = maxPowerW[i] * idlePowerFraction;
            chargeW[i] = maxPowerW[i] * chargeRateFraction;
            capacityJ[i] = maxPowerW[i] * episodeDurationSec * depletionFactor;
            floorJ[i] = capacityJ[i] * energyFloorFraction;
        }
        resetAllFull();
    }

    /**
     * Reset every host's battery to full capacity.
     *
     * <p><b>CHARGE-DISCHARGE MODEL:</b> callers must call this EXACTLY ONCE,
     * right after construction (see the constructor, which already does this) --
     * NOT once per episode anymore. The whole point of adding charge(t) is to let
     * battery levels persist and find their own equilibrium across many episodes;
     * calling this per-episode would silently revert to the old (confirmed
     * too-narrow-headroom) behaviour. Kept public only for tests / a future
     * periodic-reset experiment, not for per-episode use.</p>
     */
    public void resetAllFull() {
        System.arraycopy(capacityJ, 0, remainingJ, 0, numberOfHost);
    }

    /**
     * Advance host {@code hostId}'s battery by one time-slot -- CHARGE-DISCHARGE:
     * draw(t) (load-dependent) and charge(t) (constant trickle) both apply every
     * tick, so E(t) can rise or fall depending on which currently dominates.
     *
     * @param hostId         0-based Edge Host index
     * @param utilizationPct combined utilization of that host in this slot, 0-100
     * @param deltaSeconds   time-slot length (Δt)
     */
    public void tick(int hostId, double utilizationPct, double deltaSeconds) {
        double util = Math.max(0.0, Math.min(100.0, utilizationPct)) / 100.0;
        double drawW = idlePowerW[hostId] + (maxPowerW[hostId] - idlePowerW[hostId]) * util;
        double netW = drawW - chargeW[hostId];
        double updated = remainingJ[hostId] - netW * deltaSeconds;
        remainingJ[hostId] = Math.max(floorJ[hostId], Math.min(capacityJ[hostId], updated));
    }

    /** Remaining battery as a percentage of capacity (0-100) — this is E_i^t in the state vector. */
    public double getRemainingPct(int hostId) {
        return 100.0 * remainingJ[hostId] / capacityJ[hostId];
    }

    /** True once a host's battery has reached zero (Constraint C5-style hard failure). */
    public boolean isDead(int hostId) {
        return remainingJ[hostId] <= 0.0;
    }

    public int getNumberOfHost() {
        return numberOfHost;
    }

    /** Lowest remaining battery across all hosts, as a percentage of capacity (0-100). */
    public double getMinRemainingPct() {
        double min = Double.MAX_VALUE;
        for (int i = 0; i < numberOfHost; i++) {
            min = Math.min(min, getRemainingPct(i));
        }
        return (numberOfHost > 0) ? min : 0.0;
    }

    /** Highest remaining battery across all hosts, as a percentage of capacity (0-100). */
    public double getMaxRemainingPct() {
        double max = -Double.MAX_VALUE;
        for (int i = 0; i < numberOfHost; i++) {
            max = Math.max(max, getRemainingPct(i));
        }
        return (numberOfHost > 0) ? max : 0.0;
    }

    /** Mean remaining battery across all hosts, as a percentage of capacity (0-100). */
    public double getMeanRemainingPct() {
        double sum = 0.0;
        for (int i = 0; i < numberOfHost; i++) {
            sum += getRemainingPct(i);
        }
        return (numberOfHost > 0) ? sum / numberOfHost : 0.0;
    }

    /**
     * REBOOT-RESILIENCE (2026-09-20): writes remainingJ[] to a small text file
     * (one "hostN=<joules>" line per host) so a killed/rebooted process can
     * resume with real battery state instead of restarting at full charge.
     * Called once per completed episode from BaselineMainApp -- best-effort,
     * a failed write just means the next resume falls back to fresh battery.
     */
    public void saveState(String path) {
        try (java.io.PrintWriter pw = new java.io.PrintWriter(new java.io.FileWriter(path))) {
            for (int i = 0; i < numberOfHost; i++) {
                pw.println("host" + i + "=" + remainingJ[i]);
            }
        } catch (java.io.IOException e) {
            SimLoggerSafePrint("EdgeEnergyManager: saveState failed: " + e.getMessage());
        }
    }

    /**
     * Loads remainingJ[] from a saveState() file if it exists (called right
     * after construction, before resetAllFull()'s full-charge values would
     * otherwise be used). Values are clamped to [floor, capacity] in case the
     * file is stale relative to a since-changed depletion_factor. Returns
     * false (leaving the fresh-charge state untouched) if no file is found or
     * it can't be parsed -- a missing/corrupt state file must never crash the
     * run, only cost it a fresh-battery restart.
     */
    public boolean loadStateIfPresent(String path) {
        java.io.File f = new java.io.File(path);
        if (!f.exists()) return false;
        try {
            for (String line : java.nio.file.Files.readAllLines(f.toPath())) {
                int eq = line.indexOf('=');
                if (eq < 0 || !line.startsWith("host")) continue;
                int idx = Integer.parseInt(line.substring(4, eq));
                double val = Double.parseDouble(line.substring(eq + 1));
                if (idx >= 0 && idx < numberOfHost) {
                    remainingJ[idx] = Math.max(floorJ[idx], Math.min(capacityJ[idx], val));
                }
            }
            return true;
        } catch (Exception e) {
            SimLoggerSafePrint("EdgeEnergyManager: loadStateIfPresent failed, starting fresh: " + e.getMessage());
            return false;
        }
    }

    private static void SimLoggerSafePrint(String msg) {
        try {
            edu.boun.edgecloudsim.utils.SimLogger.printLine(msg);
        } catch (Throwable ignored) {
            System.err.println(msg);
        }
    }

    /**
     * Reads edge_devices.xml's top-level <energy_model> element (same Document
     * already parsed by SimSettings for per-host power_w/vram_mb, see
     * DualChannelEdgeServerManager for the identical read-XML-directly
     * pattern). Returns null if the element is absent -- parseDoubleTag
     * below falls back to its default in that case, so an older
     * edge_devices.xml without this block still works unchanged.
     */
    private static org.w3c.dom.Element readEnergyModelElement() {
        org.w3c.dom.Document doc = edu.boun.edgecloudsim.core.SimSettings.getInstance().getEdgeDevicesDocument();
        org.w3c.dom.NodeList nl = doc.getElementsByTagName("energy_model");
        return (nl.getLength() > 0) ? (org.w3c.dom.Element) nl.item(0) : null;
    }

    private static double parseDoubleTag(org.w3c.dom.Element el, String tag, double def) {
        if (el == null) {
            return def;
        }
        org.w3c.dom.NodeList nl = el.getElementsByTagName(tag);
        if (nl.getLength() > 0 && nl.item(0) != null) {
            try {
                return Double.parseDouble(nl.item(0).getTextContent().trim());
            } catch (NumberFormatException ignored) {
                // fall through to default
            }
        }
        return def;
    }
}
