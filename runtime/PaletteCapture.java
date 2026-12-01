import com.google.gson.GsonBuilder;
import com.google.gson.Gson;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.SectionPos;
import net.minecraft.world.level.Level;
import net.minecraft.world.level.ChunkPos;
import net.minecraft.network.protocol.game.ClientboundLightUpdatePacket;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.LightLayer;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.client.main.Main;
import net.minecraft.server.MinecraftServer;
import org.joml.Matrix4f;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.LinkedHashMap;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Locale;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

/** Start the unmodified client, drive only this process, and persist its native framebuffer. */
public final class PaletteCapture {
    private record View(String id, double x, double feetY, double z, double[] target, int page, Integer clock_ticks, boolean cloudless, String capture_lighting_mode) {
    }

    private record Cell(int x, int y, int z, int page) {}
    private record Layout(Cell[] blocks) {}

    public static void main(String[] args) throws Exception {
        Thread driver = new Thread(() -> {
            try {
                capture();
            } catch (Throwable e) {
                e.printStackTrace();
                System.exit(2);
            }
        }, "palette-lab-capture");
        driver.setDaemon(true);
        driver.start();
        Main.main(args);
    }

    private static void command(MinecraftServer server, String text) {
        server.getCommands().performPrefixedCommand(server.createCommandSourceStack(), text);
    }

    private static long sampleSkyAndState(Level level, Cell cell) {
        var pos = new BlockPos(cell.x(), cell.y(), cell.z());
        long value = Block.getId(level.getBlockState(pos));
        for (var side : Direction.values())
            value = (value << 4) | level.getBrightness(LightLayer.SKY, pos.relative(side));
        return value;
    }

    private static Map<BlockPos, BlockState> reconcileShapes(MinecraftServer server, ArrayList<Cell> cells) {
        var level = server.overworld();
        var authored = new HashMap<BlockPos, BlockState>();
        for (Cell cell : cells) {
            var pos = new BlockPos(cell.x(), cell.y(), cell.z());
            authored.put(pos, level.getBlockState(pos));
        }
        for (int pass = 0; pass < 8; pass++) {
            var changes = new LinkedHashMap<BlockPos, BlockState>();
            for (var entry : authored.entrySet()) {
                var pos = entry.getKey();
                var state = level.getBlockState(pos);
                var actual = Block.updateFromNeighbourShapes(state, level, pos);
                if (state != actual) changes.put(pos, actual);
            }
            if (changes.isEmpty()) return authored;
            // Apply each vanilla result to the live world, then check convergence against
            // those neighbors. Known-shape writes avoid an unordered recursive cascade.
            int flags = Block.UPDATE_CLIENTS | Block.UPDATE_KNOWN_SHAPE | Block.UPDATE_SUPPRESS_DROPS;
            changes.forEach((pos, state) -> level.setBlock(pos, state, flags));
        }
        throw new IllegalStateException("Fixture neighbor shapes did not settle");
    }

    private static void waitReady(Minecraft mc, View view, ArrayList<Cell> cells, double yaw, double pitch,
                                  int clock, long stableMs) throws Exception {
        var sections = new HashSet<SectionPos>();
        for (Cell cell : cells) sections.add(SectionPos.of(cell.x() >> 4, cell.y() >> 4, cell.z() >> 4));
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(35);
        long readySince = 0;
        while (System.nanoTime() < deadline) {
            boolean ready = mc.submit(() -> {
                Camera c = ClientView.camera(mc);
                return !ClientView.obstructed(mc) && mc.level.getOverworldClockTime() % 24000 == clock
                    && Math.abs(c.position().x() - view.x()) < .01
                    && Math.abs(c.position().y() - (view.feetY() + 1.62)) < .01
                    && Math.abs(c.position().z() - view.z()) < .01
                    && Math.abs(Math.IEEEremainder(c.yRot() - yaw, 360)) < .02
                    && Math.abs(c.xRot() - pitch) < .02
                    && sections.stream().allMatch(section -> ClientView.meshReady(mc, section.center()));
            }).get(10, TimeUnit.SECONDS);
            long now = System.nanoTime();
            if (ready) {
                if (readySince == 0) readySince = now;
                if (now - readySince >= TimeUnit.MILLISECONDS.toNanos(stableMs)) return;
            } else {
                readySince = 0;
            }
            Thread.sleep(50);
        }
        throw new IllegalStateException("Native camera, clock or visible section meshes did not settle for " + view.id());
    }

    private static void reloadLitScene(Minecraft mc, MinecraftServer server, ArrayList<Cell> cells,
                                       String tp, boolean resend) throws Exception {
        // Finish light work with the player still tracking the built chunks. A later
        // full chunk packet then carries the final light sections together with the blocks.
        var waitForLight = server.submit(() -> {
            var chunks = new HashSet<Long>();
            var pending = new ArrayList<CompletableFuture<?>>();
            var engine = server.overworld().getChunkSource().getLightEngine();
            for (var cell : cells) {
                int x = cell.x() >> 4, z = cell.z() >> 4;
                if (chunks.add(((long)x << 32) | Integer.toUnsignedLong(z)))
                    pending.add(engine.waitForPendingTasks(x, z));
            }
            return CompletableFuture.allOf(pending.toArray(CompletableFuture[]::new));
        }).get(20, TimeUnit.SECONDS);
        waitForLight.get(30, TimeUnit.SECONDS);
        var prior = resend ? null : server.submit(() -> cells.stream()
            .mapToLong(cell -> sampleSkyAndState(server.overworld(), cell)).toArray()).get(30, TimeUnit.SECONDS);
        server.submit(() -> command(server, "tp @a 0.5 160 0.5")).get(20, TimeUnit.SECONDS);
        var sample = cells.get(0);
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(45);
        while (mc.submit(() -> mc.level.getChunkSource().hasChunk(sample.x() >> 4, sample.z() >> 4)).get(10, TimeUnit.SECONDS)) {
            if (System.nanoTime() >= deadline) throw new IllegalStateException("Fixture chunks failed to unload");
            Thread.sleep(100);
        }
        server.submit(() -> command(server, tp)).get(20, TimeUnit.SECONDS);
        var chunks = new HashSet<ChunkPos>();
        for (var cell : cells) chunks.add(new ChunkPos(cell.x() >> 4, cell.z() >> 4));
        deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(45);
        while (!mc.submit(() -> chunks.stream().allMatch(
                chunk -> mc.level.getChunkSource().hasChunk(chunk.x(), chunk.z()))).get(10, TimeUnit.SECONDS)) {
            if (System.nanoTime() >= deadline) throw new IllegalStateException("Fixture chunks failed to reload");
            Thread.sleep(100);
        }
        var expected = !resend ? prior : server.submit(() -> {
            var level = server.overworld();
            var engine = level.getChunkSource().getLightEngine();
            var halo = new HashSet<ChunkPos>();
            for (var chunk : chunks)
                for (int x = -1; x <= 1; x++)
                    for (int z = -1; z <= 1; z++)
                        halo.add(new ChunkPos(chunk.x() + x, chunk.z() + z));
            var player = server.getPlayerList().getPlayers().getFirst();
            for (var chunk : halo)
                player.connection.send(new ClientboundLightUpdatePacket(chunk, engine, null, null));
            return cells.stream().mapToLong(cell -> sampleSkyAndState(level, cell)).toArray();
        }).get(30, TimeUnit.SECONDS);
        deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(30);
        while (true) {
            int mismatch = mc.submit(() -> {
                for (int i = 0; i < cells.size(); i++)
                    if (sampleSkyAndState(mc.level, cells.get(i)) != expected[i]) return i;
                return -1;
            }).get(10, TimeUnit.SECONDS);
            if (mismatch < 0) break;
            if (System.nanoTime() >= deadline) {
                var cell = cells.get(mismatch);
                long actual = mc.submit(() -> sampleSkyAndState(mc.level, cell)).get(10, TimeUnit.SECONDS);
                throw new IllegalStateException("Client blocks or sky light disagree at " + cell +
                    " server=" + Long.toHexString(expected[mismatch]) + " client=" + Long.toHexString(actual));
            }
            Thread.sleep(150);
        }
        var occupiedSections = mc.submit(() -> {
            var sections = new HashSet<SectionPos>();
            for (var cell : cells) {
                var pos = new BlockPos(cell.x(), cell.y(), cell.z());
                if (!mc.level.getBlockState(pos).isAir()) sections.add(SectionPos.of(pos));
            }
            return sections;
        }).get(20, TimeUnit.SECONDS);
        deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(40);
        while (!mc.submit(() -> occupiedSections.stream().allMatch(
                section -> ClientView.meshReady(mc, section.center()))).get(10, TimeUnit.SECONDS)) {
            if (System.nanoTime() >= deadline) throw new IllegalStateException("Occupied fixture sections lack rendered meshes");
            Thread.sleep(150);
        }
    }

    private static void capture() throws Exception {
        Path out = Path.of(System.getProperty("palette.capture.dir"));
        Files.createDirectories(out);
        long deadline = System.nanoTime() + TimeUnit.MINUTES.toNanos(4);
        while (Minecraft.getInstance() == null || Minecraft.getInstance().player == null
                  || Minecraft.getInstance().getSingleplayerServer() == null) {
            if (System.nanoTime() > deadline) throw new IllegalStateException("Private world failed to open");
            Thread.sleep(200);
        }
        Minecraft mc = Minecraft.getInstance();
        MinecraftServer server = mc.getSingleplayerServer();
        mc.submit(() -> {
            mc.options.pauseOnLostFocus = false;
            mc.options.bobView().set(false);
            mc.options.fov().set(55);
            mc.options.fovEffectScale().set(0.0);
            ClientView.hideHud(mc);
        }).get(20, TimeUnit.SECONDS);
        server.submit(() -> {
            command(server, "forceload add -32 -16 31 15");
            command(server, "gamemode spectator @a");
            command(server, "time set noon");
            command(server, "weather clear");
            command(server, "gamerule minecraft:advance_time false");
            command(server, "gamerule minecraft:advance_weather false");
        }).get(60, TimeUnit.SECONDS);
        Thread.sleep(2500);
        Path viewsPath = out.getParent().resolve("views.json");
        if (!Files.isRegularFile(viewsPath)) throw new IllegalStateException("Missing views.json");
        Gson gson = new Gson();
        boolean baseTexelCutouts = Boolean.getBoolean("palette.capture.baseTexelCutouts");
        boolean reconcileNeighborShapes = Boolean.getBoolean("palette.capture.reconcileNeighborShapes");
        boolean readinessSettle = Boolean.getBoolean("palette.capture.readinessSettle");
        View[] selected = gson.fromJson(Files.readString(viewsPath), View[].class);
        var pages = new HashMap<Integer, ArrayList<Cell>>();
        try (var reader = Files.newBufferedReader(out.getParent().resolve("layout.json"))) {
            for (var cell : gson.fromJson(reader, Layout.class).blocks())
                pages.computeIfAbsent(cell.page(), key -> new ArrayList<>()).add(cell);
        }
        var ids = BuiltInRegistries.BLOCK.keySet().stream().map(Object::toString).sorted().toList();
        Files.writeString(out.getParent().resolve("runtime-block-registry.json"),gson.toJson(ids));
        var built = new java.util.HashSet<Integer>();
        var authoredPages = new HashMap<Integer, Map<BlockPos, BlockState>>();
        for (View v : selected) {
            if (Files.exists(out.getParent().resolve("stop-capture"))) break;
            double eyeY = v.feetY() + 1.62;
            double dx = v.target()[0] - v.x(), dz = v.target()[2] - v.z();
            double yaw = Math.toDegrees(Math.atan2(-dx,dz));
            double pitch = -Math.toDegrees(Math.atan2(v.target()[1]-eyeY,Math.hypot(dx,dz)));
            String tp = String.format(Locale.ROOT, "tp @a %.5f %.5f %.5f %.7f %.7f",v.x(),v.feetY(),v.z(),yaw,pitch);
            int expectedTicks = v.clock_ticks() == null ? 6000 : v.clock_ticks();
            if (v.cloudless()) {
                mc.submit(() -> mc.options.cloudStatus().set(net.minecraft.client.CloudStatus.OFF)).get(20, TimeUnit.SECONDS);
            }
            server.submit(() -> {
                command(server,tp);
                if (v.clock_ticks() != null) command(server, "time set " + expectedTicks);
            }).get(30, TimeUnit.SECONDS);
            boolean newPage = built.add(v.page());
            if (newPage) {
                Thread.sleep(1000);
                server.submit(() -> {
                    var loaded = new HashSet<Long>();
                    for (var cell : pages.get(v.page())) {
                        int x = cell.x() >> 4, z = cell.z() >> 4;
                        if (loaded.add(((long)x << 32) | Integer.toUnsignedLong(z)))
                            server.overworld().getChunk(x, z);
                    }
                    command(server,"function palette_lab:page_"+v.page());
                    if (reconcileNeighborShapes)
                        authoredPages.put(v.page(), reconcileShapes(server, pages.get(v.page())));
                }).get(60,TimeUnit.SECONDS);
                if ("reload".equals(v.capture_lighting_mode()) || "resync".equals(v.capture_lighting_mode()))
                    reloadLitScene(mc, server, pages.get(v.page()), tp, "resync".equals(v.capture_lighting_mode()));
            }
            // Wait for chunk meshes, the initial loading fade and camera interpolation.
            if (readinessSettle)
                waitReady(mc, v, pages.get(v.page()), yaw, pitch, expectedTicks, v == selected[0] ? 3000 : newPage ? 1000 : 650);
            else
                Thread.sleep(v==selected[0] ? 6500 : 2300);
            {
                var rows = server.submit(() -> {
                    var actual = new ArrayList<Map<String,Object>>();
                    for (var cell : pages.get(v.page())) {
                        int x=cell.x(), y=cell.y(), z=cell.z();
                        var pos=new BlockPos(x,y,z);
                        var level = server.overworld();
                        var state = level.getBlockState(pos);
                        var readback = new LinkedHashMap<String,Object>(Map.of("x",x,"y",y,"z",z,
                            "block_id",BuiltInRegistries.BLOCK.getKey(state.getBlock()).getPath(),"state",state.toString(),
                            "south_sky_light",level.getBrightness(LightLayer.SKY,pos.south()),
                            "south_block_light",level.getBrightness(LightLayer.BLOCK,pos.south())));
                        if (reconcileNeighborShapes) {
                            var authored = authoredPages.get(v.page()).get(pos);
                            var verified = Block.updateFromNeighbourShapes(state, level, pos);
                            if (verified != state)
                                throw new IllegalStateException("Native fixture shape no longer reconciles at " + pos);
                            if (state != authored) readback.put("authored_state", authored.toString());
                        }
                        if (Boolean.getBoolean("palette.capture.modelOffsets")) {
                            var offset = state.getOffset(pos);
                            readback.put("model_offset", List.of(offset.x, offset.y, offset.z));
                            var skipped = new ArrayList<String>();
                            for (var direction : Direction.values()) {
                                if (state.skipRendering(level.getBlockState(pos.relative(direction)), direction))
                                    skipped.add(direction.getName());
                            }
                            readback.put("skipped_faces", skipped);
                        }
                        actual.add(readback);
                    }
                    return actual;
                }).get(30,TimeUnit.SECONDS);
                Files.writeString(out.resolve(v.id()+"-blocks.json"),gson.toJson(rows));
            }
            CompletableFuture<Void> saved = new CompletableFuture<>();
            mc.submit(() -> {
                Camera c = ClientView.camera(mc);
                if (Math.abs(c.position().x()-v.x())>.03 || Math.abs(c.position().z()-v.z())>.03)
                    throw new IllegalStateException("Teleport not applied: "+c.position());
                if (ClientView.obstructed(mc))
                    throw new IllegalStateException("View obstructed by a screen or overlay");
                var info = new LinkedHashMap<String,Object>();
                info.put("id",v.id());
                info.put("eye_world",new double[]{c.position().x(),c.position().y(),c.position().z()});
                info.put("yaw_pitch_deg",new float[]{c.yRot(),c.xRot()});
                info.put("vertical_fov_deg",c.getFov());
                info.put("view_rotation_projection",c.getViewRotationProjectionMatrix(new Matrix4f()).get(new float[16]));
                if (v.cloudless()) {
                    if (v.capture_lighting_mode() != null)
                        info.put("capture_lighting_mode", v.capture_lighting_mode());
                    if ("reload".equals(v.capture_lighting_mode()) || "resync".equals(v.capture_lighting_mode()))
                        info.put("client_skylight_checked_cells", pages.get(v.page()).size());
                    info.put("clouds", mc.options.getCloudStatus().getSerializedName());
                    if (mc.options.getCloudStatus() != net.minecraft.client.CloudStatus.OFF)
                        throw new IllegalStateException("Clouds enabled");
                }
                info.put("clock_ticks",mc.level.getOverworldClockTime());
                info.put("raining",mc.level.isRaining());
                info.put("thundering",mc.level.isThundering());
                info.put("hud_hidden",ClientView.hidden(mc));
                info.put("minecraft_version",net.minecraft.SharedConstants.getCurrentVersion().id());
                if (baseTexelCutouts) {
                    if (!ClientView.baseTexelFiltering(mc))
                        throw new IllegalStateException("Base texel profile requires mipmaps and terrain filtering disabled");
                    info.put("terrain_filtering", "none");
                    info.put("mipmap_levels", 0);
                }
                if (reconcileNeighborShapes) info.put("neighbor_shapes_reconciled",true);
                if (readinessSettle) info.put("settle_policy", "ready");
                var packs=mc.getResourcePackRepository().getSelectedIds();
                info.put("resource_packs",packs);
                String expectedPack=System.getProperty("palette.capture.pack");
                if(expectedPack!=null && !packs.contains(expectedPack)) {
                    throw new IllegalStateException("Requested resource pack was not active: "+packs);
                }
                if (mc.level.getOverworldClockTime()%24000!=expectedTicks || mc.level.isRaining() || mc.level.isThundering())
                    throw new IllegalStateException("Weather or clock assertion failed: "+info);
                Screenshot.takeScreenshot(ClientView.renderTarget(mc), frame -> {
                    try (frame) {
                        frame.writeToFile(out.resolve(v.id()+".png"));
                        info.put("image_size",new int[]{frame.getWidth(),frame.getHeight()});
                        Path receipt = out.resolve(v.id()+".json");
                        Path provisional = out.resolve(v.id()+".json.tmp");
                        Files.writeString(provisional,new GsonBuilder().setPrettyPrinting().create().toJson(info));
                        Files.move(provisional, receipt, StandardCopyOption.ATOMIC_MOVE);
                        System.out.println("[PALETTE] saved "+v.id()+" "+info.get("clock_ticks"));
                        saved.complete(null);
                    } catch (Throwable err) {
                        saved.completeExceptionally(err);
                    }
                });
            }).get(30, TimeUnit.SECONDS);
            saved.get(30,TimeUnit.SECONDS);
        }
        server.submit(() -> {
            command(server,"gamemode creative @a");
            command(server,"tp @a 0.5 65 29.5 180 0");
            command(server,"forceload remove -32 -16 31 15");
            server.saveEverything(true,true,true);
        }).get(45,TimeUnit.SECONDS);
        mc.execute(mc::stop);
    }
}
